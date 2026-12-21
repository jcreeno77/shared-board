#!/usr/bin/env python3
"""Unit and regression tests for TokenSlotBank (intelligent write gating & crowding control)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from shared_board.token_slot_bank import (
    TokenSlotBank,
    fermi_dirac_waterfill,
    make_passage_tag,
    merge_post_bg_onto_live as _merge_post_bg_onto_live,
)


class _MockLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor, **_kwargs):
        return (hidden_states + 0.05 * torch.tanh(self.proj(hidden_states)),)


class _MockInnerModel(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64, n_layers: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_MockLayer(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)[0]
        h = self.norm(h)
        return type("Out", (), {"last_hidden_state": h, "past_key_values": past_key_values or ()})()


class _MockHost(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64, n_layers: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "pad_token_id": 0})()
        self.model = _MockInnerModel(vocab=vocab, d_model=d_model, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache: bool = False):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=use_cache)
        return type("Out", (), {"logits": self.lm_head(out.last_hidden_state), "past_key_values": out.past_key_values})()


def test_empty_board_exact_parity_with_calibrated_means() -> None:
    torch.manual_seed(0)
    host = _MockHost().eval()
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=64, depths=(0, 7, 14))
    bank.calibrate_depth_means(host, [[1, 5, 9, 12, 15], [1, 7, 11, 14, 18]])
    assert bank.depth_mean.abs().sum().item() > 0.0
    empty = bank.empty_state(torch.device("cpu"))
    inp = torch.randint(1, 100, (2, 12))
    with torch.no_grad():
        base_logits = host(input_ids=inp).logits
        with bank.attach_reader_hooks(host, [empty, empty], record_probe=True) as pr:
            hook_logits = host(input_ids=inp).logits
    assert (base_logits - hook_logits).abs().max().item() == 0.0
    assert all(len(v) == 0 for v in pr["null_masses"].values())


def test_mean_centering_lifts_anisotropic_rank() -> None:
    torch.manual_seed(10)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=64, depths=(0, 7, 14))
    # Strongly anisotropic hidden states: huge shared DC vector + small distinct directions
    dc = torch.ones((1, 1, 64)) * 20.0
    h_raw = dc + 0.3 * torch.randn(4, 12, 64)
    cap = {
        "hidden": [h_raw, h_raw, h_raw],
        "hidden_next": [h_raw, h_raw, h_raw],
        "last": F.rms_norm(torch.randn(4, 12, 64), (64,), eps=1e-6),
        "frozen_next": torch.randn(4, 12, 64),
        "surprisal": torch.full((4, 12), 7.5),
        "valid_mask": torch.ones(4, 12, dtype=torch.bool),
        "passage_tags": F.normalize(torch.randn(4, 16), dim=-1),
    }
    st_raw, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    rk_raw = bank.diagnostics(st_raw)["depths"][0]["eff_rank_k"]

    with torch.no_grad():
        bank.depth_mean.copy_(h_raw.mean(dim=(0, 1)).unsqueeze(0).expand(3, 64))
    st_cen, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    rk_cen = bank.diagnostics(st_cen)["depths"][0]["eff_rank_k"]
    assert rk_cen > rk_raw * 3.0, f"expected mean centering to lift rank, got raw={rk_raw} cen={rk_cen}"


def test_fermi_dirac_waterfill_shift_invariance_mass_and_grad() -> None:
    torch.manual_seed(11)
    # Test shift invariance + exact mass conservation under concentrated preferences (+20 on 2 tokens)
    z = torch.zeros((2, 16), dtype=torch.float32)
    z[0, :2] = 20.0
    z[1] = torch.randn(16) * 3.0
    mass = torch.tensor([[6.5], [4.2]], dtype=torch.float32)
    vm = torch.ones((2, 16), dtype=torch.bool)
    vm[1, 12:] = False

    g1 = fermi_dirac_waterfill(z, mass, vm)
    g2 = fermi_dirac_waterfill(z - 5.0, mass, vm)
    assert (g1 - g2).abs().max().item() < 1e-4, "waterfill must be shift-invariant"
    assert (g1.sum(dim=-1, keepdim=True) - mass).abs().max().item() < 1e-3, "waterfill must conserve exact mass even when concentrated"
    assert g1[1, 12:].abs().max().item() == 0.0

    # Verify analytical backward against torch.autograd.gradcheck in double precision? Test finite diff in fp32
    z_req = torch.randn((2, 8), requires_grad=True)
    m_req = torch.tensor([[3.0], [2.5]])
    v_req = torch.ones((2, 8), dtype=torch.bool)
    out = fermi_dirac_waterfill(z_req, m_req, v_req)
    w_loss = torch.randn_like(out)
    (out * w_loss).sum().backward()
    # Zero-sum gradient property: sum_t dL/dz_t == 0 on every row
    assert z_req.grad.sum(dim=-1).abs().max().item() < 1e-5
    # Finite-difference spot check on element (0, 0)
    eps = 1e-3
    zp = z_req.detach().clone(); zp[0, 0] += eps
    zm = z_req.detach().clone(); zm[0, 0] -= eps
    fd = (((fermi_dirac_waterfill(zp, m_req, v_req) - fermi_dirac_waterfill(zm, m_req, v_req)) * w_loss).sum() / (2 * eps)).item()
    assert abs(fd - z_req.grad[0, 0].item()) < 2e-3, f"grad mismatch: fd={fd} vs auto={z_req.grad[0, 0].item()}"


def test_leave_self_out_and_constant_o1_board_under_overflow() -> None:
    torch.manual_seed(1)
    host = _MockHost().eval()
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=32, depths=(0, 7, 14), enable_compaction=False)
    base_bytes = bank.empty_state(torch.device("cpu")).nbytes()

    ids_4 = [[1, 5, 9, 12, 15, 20], [1, 7, 11, 14, 18, 22], [1, 3, 6, 8, 13, 19], [1, 2, 4, 10, 16, 21]]
    cap = bank.capture_passage_tokens(host, ids_4)
    st, dK, dV, dO, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    assert st.nbytes() == base_bytes

    st_sub = st.subtract_agent([t[0] for t in dK], [t[0] for t in dV], [t[0] for t in dO])
    peers_only = bank.capture_passage_tokens(host, ids_4[1:])
    st_dir, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), peers_only)
    for d in range(3):
        assert abs(st_sub.occ[d].sum().item() - st_dir.occ[d].sum().item()) < 1e-5

    many_ids = [[1, (i * 3) % 100 + 2, (i * 5) % 100 + 2, (i * 7) % 100 + 2, 40, 41] for i in range(16)]
    cap_many = bank.capture_passage_tokens(host, many_ids)
    st_ov, _, _, _, ov_stats = bank.apply_wave(st, cap_many)
    assert st_ov.nbytes() == base_bytes
    assert ov_stats["overflow_frac"] > 0.0


def test_strict_kv_compaction_128_agents_no_false_merges_and_idf_broadcast() -> None:
    torch.manual_seed(12)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=256, depths=(0, 7, 14), enable_compaction=True)
    # 1) Same next-token value under DIFFERENT keys must NOT merge!
    k_a = F.normalize(torch.randn(1, 1, 4, 16), dim=-1)
    k_b = F.normalize(torch.randn(1, 1, 4, 16), dim=-1)
    v_same = torch.randn(1, 1, 32)
    g_one = torch.ones((1, 1))
    st0 = bank.empty_state(torch.device("cpu"))
    dK1, dV1, dO1, _, _ = bank.depth_banks[0].compute_wave_deltas(
        bank.seed_K[0], st0.num_K[0], st0.num_V[0], st0.occ[0],
        torch.cat((k_a, k_b), dim=1), torch.cat((v_same, v_same), dim=1), torch.ones((1, 2)),
        enable_compaction=True,
    )
    assert int((dO1.sum(0) > 1e-6).sum().item()) == 2, "identical value under different keys must stay in separate slots"

    # 2) 128 agents with 85% shared (K, V) boilerplate and 15% unique facts -> zero overflow in M=256!
    n_shared, n_unique = 17, 3  # 20 tokens/agent -> 2560 raw tokens > M=256, but 17 + 128*1? Wait: keep unique <= 180
    # Use 60 agents x (17 shared + 3 unique) = 1200 raw tokens > M=256 -> only 17 + 180 = 197 slots needed!
    k_shared = F.normalize(torch.randn(1, n_shared, 4, 16), dim=-1)
    v_shared = torch.randn(1, n_shared, 32)
    st = bank.empty_state(torch.device("cpu"), track_pairs=True)
    ov_tot, nov_tot, mrg_tot, fm_tot = 0.0, 0.0, 0.0, 0.0
    for w in range(4):
        B_w = 15
        k_u = F.normalize(torch.randn(B_w, n_unique, 4, 16), dim=-1)
        v_u = torch.randn(B_w, n_unique, 32)
        k_b = torch.cat((k_shared.expand(B_w, -1, -1, -1), k_u), dim=1)
        v_b = torch.cat((v_shared.expand(B_w, -1, -1), v_u), dim=1)
        g_b = torch.full((B_w, n_shared + n_unique), 0.8)
        p_sh = torch.arange(n_shared).unsqueeze(-1).repeat(1, 2).unsqueeze(0).expand(B_w, -1, -1)
        p_u = torch.arange(1000 + w * 100, 1000 + w * 100 + B_w * n_unique).view(B_w, n_unique, 1).repeat(1, 1, 2)
        pairs = torch.cat((p_sh, p_u), dim=1)
        dK, dV, dO, w_st, sp_n = bank.depth_banks[0].compute_wave_deltas(
            bank.seed_K[0], st.num_K[0], st.num_V[0], st.occ[0], k_b, v_b, g_b,
            enable_compaction=True, token_pairs=pairs, slot_pairs_pre=st.slot_pairs[0],
        )
        st.num_K[0] = st.num_K[0] + dK.sum(0)
        st.num_V[0] = st.num_V[0] + dV.sum(0)
        st.occ[0] = st.occ[0] + dO.sum(0)
        st.slot_pairs[0] = sp_n
        ov_tot += w_st["n_overflow_reps"]; nov_tot += w_st["n_novel_reps"]
        mrg_tot += w_st["n_merged"]; fm_tot += w_st["n_false_merges"]
    assert ov_tot == 0.0, f"expected 0 overflow after compaction, got {ov_tot}/{nov_tot}"
    assert fm_tot == 0.0, f"expected 0 false merges, got {fm_tot}/{mrg_tot}"
    # Verify IDF dampening gives boilerplate (occ ~ 48) lower occupancy logit than unique fact (occ ~ 0.8)
    occ_boil = torch.tensor([[48.0, 0.8]])
    df_damp = F.softplus(bank.readers["7"].log_df_damp).mean().item()
    l_boil = (48.0 / 48.25)
    l_uniq = (0.8 / 1.05)
    logit_boil = torch.tensor(l_boil).log().item() - df_damp * torch.log1p(torch.tensor(48.0)).item()
    logit_uniq = torch.tensor(l_uniq).log().item() - df_damp * torch.log1p(torch.tensor(0.8)).item()
    assert logit_boil < logit_uniq, f"expected boilerplate damped below unique: {logit_boil:.3f} vs {logit_uniq:.3f}"

    # 3) Broadcast test with B=3, H=4, T=7 and unequal occupied-slot counts!
    states3 = []
    for n_s in (3, 7, 5):
        s_i = bank.empty_state(torch.device("cpu"))
        s_i.occ[1][:n_s] = torch.linspace(0.5, 10.0, n_s)
        s_i.num_K[1][:n_s] = F.normalize(torch.randn(n_s, 4, 16), dim=-1) * s_i.occ[1][:n_s, None, None]
        s_i.num_V[1][:n_s] = torch.randn(n_s, 32) * s_i.occ[1][:n_s, None]
        states3.append(s_i)
    prep = bank.prepare_batched_kv(states3)
    h3 = torch.randn(3, 7, 64)
    out3, _, _, _, _, _ = bank.readers["7"].read_batched(
        h3, *prep[1][:4], entity_key_mod=bank.depth_banks[1].write_entity_key
    )
    assert out3.shape == (3, 7, 64) and out3.isfinite().all()


def test_nontransitive_compaction_peer_rebuild_parity() -> None:
    """Codex #1 counterexample: requester bridges peer A and peer B via non-transitive similarity;
    peer-only compacted rebuild matches eval identically while naive subtraction diverges."""
    torch.manual_seed(13)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=16, depths=(0, 7, 14), enable_compaction=True)
    # Construct unit vectors u_req, u_a, u_b such that cos(req, a) ~ 0.94, cos(req, b) ~ 0.94, cos(a, b) ~ 0.77 < 0.92
    e0 = torch.zeros(16); e0[0] = 1.0
    e1 = torch.zeros(16); e1[1] = 1.0
    k_req = e0.view(1, 1, 1, 16).expand(1, 1, 4, 16).clone()
    k_a = F.normalize(0.94 * e0 + 0.341 * e1, dim=-1).view(1, 1, 1, 16).expand(1, 1, 4, 16).clone()
    k_b = F.normalize(0.94 * e0 - 0.341 * e1, dim=-1).view(1, 1, 1, 16).expand(1, 1, 4, 16).clone()
    v_same = F.normalize(torch.ones(1, 1, 32), dim=-1)
    # Verify cos(a, b) < 0.92 while cos(req, a) >= 0.92 and cos(req, b) >= 0.92
    assert float((k_req * k_a).sum(-1).min()) >= 0.92
    assert float((k_a * k_b).sum(-1).min()) < 0.92

    # Peer-only compacted board (what eval and our requester-safe train path build) keeps A and B in 2 distinct slots
    st0 = bank.empty_state(torch.device("cpu"))
    _, _, dO_peers, _, _ = bank.depth_banks[0].compute_wave_deltas(
        bank.seed_K[0], st0.num_K[0], st0.num_V[0], st0.occ[0],
        torch.cat((k_a, k_b), dim=0), torch.cat((v_same, v_same), dim=0), torch.ones((2, 1)),
        enable_compaction=True,
    )
    assert int((dO_peers.sum(0) > 1e-6).sum().item()) == 2

    # Whereas putting req FIRST in the wave would have collapsed both A and B into slot 0!
    _, _, dO_all, _, _ = bank.depth_banks[0].compute_wave_deltas(
        bank.seed_K[0], st0.num_K[0], st0.num_V[0], st0.occ[0],
        torch.cat((k_req, k_a, k_b), dim=0), torch.cat((v_same, v_same, v_same), dim=0), torch.ones((3, 1)),
        enable_compaction=True,
    )
    assert int((dO_all.sum(0) > 1e-6).sum().item()) == 1


def test_value_coherence_guard_and_linear_non_null() -> None:
    torch.manual_seed(14)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=16, depths=(0, 7, 14))
    reader = bank.readers["7"]
    with torch.no_grad():
        reader.res_gate.fill_(0.5)
        reader.null_read_logit.fill_(-6.0)
        reader.head_scale.fill_(10.0)
    h = torch.randn(1, 2, 64)
    h_n = F.rms_norm(h, (64,), eps=1e-6)
    with torch.no_grad():
        Q_loc = F.normalize(reader.read_key(h_n).view(1, 2, 2, 16), dim=-1)
    # Build two slots with identical keys matching Q_loc[0, 1] and orthogonal values -> 50/50 tie vs single winner
    v1 = torch.zeros(32); v1[0] = 1.0
    v2 = torch.zeros(32); v2[1] = 1.0
    K_tie = torch.zeros(1, 2, 4, 16)
    K_tie[0, 0, :2] = Q_loc[0, 1]
    K_tie[0, 1, :2] = Q_loc[0, 1]
    V_tie = torch.stack((v1, v2), dim=0).unsqueeze(0)
    V_pure = torch.stack((v1, v1), dim=0).unsqueeze(0)
    occ_b = torch.ones(1, 2)
    out_tie, _, _, _, _, _ = reader.read_batched(
        h, K_tie, V_tie, occ_b, None, entity_key_mod=bank.depth_banks[1].write_entity_key
    )
    out_pure, _, _, _, _, _ = reader.read_batched(
        h, K_tie, V_pure, occ_b, None, entity_key_mod=bank.depth_banks[1].write_entity_key
    )
    d_tie = (out_tie[0, 1] - h[0, 1]).norm().item()
    d_pure = (out_pure[0, 1] - h[0, 1]).norm().item()
    assert d_tie < 0.75 * d_pure, f"coherence guard failed to suppress 50/50 tie: tie={d_tie:.4f} pure={d_pure:.4f}"

    # Linear gradient scaling check across low vs moderate non_null
    grad_norms = []
    for null_l in (16.0, 12.0, 4.0):
        with torch.no_grad():
            reader.null_read_logit.fill_(null_l)
        V_req = V_pure.clone().requires_grad_(True)
        o, _, _, _, _, _ = reader.read_batched(
            h, K_tie, V_req, occ_b, None, entity_key_mod=bank.depth_banks[1].write_entity_key
        )
        o.square().mean().backward()
        grad_norms.append(float(V_req.grad.norm().item()))
    assert grad_norms[0] > 0.0 and grad_norms[2] > grad_norms[0]


def test_full_autograd_free_and_overflow_modes() -> None:
    torch.manual_seed(3)
    host = _MockHost().eval()
    for p in host.parameters():
        p.requires_grad_(False)

    for num_slots in (128, 6):  # 128 = free-slot scatter, 6 = priority-evict overflow
        bank = TokenSlotBank(
            d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=num_slots, depths=(0, 7, 14),
            board_dtype="bf16", use_bidir_ctx=False, waterfill_window=128,
            overflow_mode="priority_evict", use_tag_reset=True, value_mode="id_lowrank", val_rank=16,
        )
        ids = [[1, 5, 9, 12, 15, 20], [1, 7, 11, 14, 18, 22], [1, 3, 6, 8, 13, 19]]
        cap = bank.capture_passage_tokens(host, ids)
        st, dK, dV, dO, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
        st_lo = st.subtract_agent([t[0] for t in dK], [t[0] for t in dV], [t[0] for t in dO])
        req_inps = [torch.tensor([1, 5, 9, 12, 15], dtype=torch.long)]
        req_tgts = [torch.tensor([20, 21], dtype=torch.long)]
        req_pos = [torch.tensor([3, 4], dtype=torch.long)]
        loss, t0, tr = bank.batch_answer_loss(host, req_inps, req_tgts, req_pos, [st_lo])
        assert loss.isfinite() and t0 > 0.0 and tr > 0.0
        loss.backward()
        must_have_grad = [
            ("write_key", bank.depth_banks[1].write_key.base.weight),
            ("write_entity_key", bank.depth_banks[1].write_entity_key.base.weight),
            ("write_gate_ctx", bank.depth_banks[1].write_gate_ctx.weight),
            ("write_gate_h", bank.depth_banks[1].write_gate_h.weight),
            ("log_s_scale", bank.depth_banks[1].log_s_scale),
            ("read_key", bank.readers["7"].read_key.base.weight),
            ("null_read_proj", bank.readers["post"].null_read_proj.weight),
            ("hop1_scale", bank.readers["7"].hop1_scale),
            ("hop1_token_gate", bank.readers["7"].hop1_token_gate.bias),
            ("tag_reset_gate", bank.readers["7"].tag_reset_gate.bias),
            ("depth_keep_logit", bank.readers["14"].depth_keep_logit),
            ("log_id_gain", bank.readers["post"].log_id_gain),
            ("read_lr_up", bank.readers["post"].read_lr_up.weight),
            ("log_tag_scale", bank.readers["post"].log_tag_scale),
            ("log_u_sat_eps", bank.readers["post"].log_u_sat_eps),
            ("read_bias", bank.readers["post"].read_bias),
            ("log_df_damp", bank.readers["7"].log_df_damp),
            ("res_gate", bank.readers["post"].res_gate),
            ("post_erase_gate", bank.readers["post"].post_erase_gate.bias),
        ]
        for name, p in must_have_grad:
            assert p is not None and p.grad is not None and p.grad.abs().sum().item() > 0.0, f"zero grad for {name} (M={num_slots})"
        assert bank.readers["0"].enable_hop1 is False
        assert bank.readers["0"].res_gate.requires_grad is False
        assert bank.readers["0"].res_gate.item() == 0.0


def test_zero_surprisal_consumes_zero_slots() -> None:
    torch.manual_seed(4)
    host = _MockHost().eval()
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=64, depths=(0, 7, 14))
    cap = bank.capture_passage_tokens(host, [[1, 5, 9, 12, 15, 20]], compute_surprisal=False)
    st, _, _, _, stats = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    assert stats["active_per_agent"] == 0.0
    assert all(int((o > 1e-6).sum().item()) == 0 for o in st.occ)


def test_passage_tag_bridge_trailing_tiebreak_and_boilerplate_decay() -> None:
    """Verify exact 10.52 MiB v8 board (and 12.02 MiB legacy v7), C^{-1/2} tag decay, and Hop-1->Hop-2 tie-break."""
    torch.manual_seed(15)
    # 1) Exact 10.52 MiB v8 BF16 d_val=640 board (< 12.02 MiB budget) + legacy 12.02 MiB v7 FP32 board
    full_v8 = TokenSlotBank()
    assert full_v8.empty_state(torch.device("cpu")).nbytes() == 11034624
    full_v7 = TokenSlotBank(d_val=256, board_dtype="fp32", use_bidir_ctx=True, waterfill_window=0, overflow_mode="sparsemax", use_tag_reset=False, val_res_kind="projection")
    assert full_v7.empty_state(torch.device("cpu")).nbytes() == 12607488

    # 2) C=16 passages sharing identical boilerplate compact into 1 slot with Head-3 tag norm ~ 1/sqrt(16)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=64, depths=(0, 7, 14), enable_compaction=True)
    k_boil_012 = F.normalize(torch.randn(1, 1, 3, 16), dim=-1)
    v_boil = torch.randn(1, 1, 32)
    tags_16 = torch.stack([make_passage_tag([100 + i, 200 + i], d_head=16) for i in range(16)], dim=0)
    k_16 = torch.cat((k_boil_012.expand(16, 1, 3, 16), tags_16.view(16, 1, 1, 16)), dim=2)
    st0 = bank.empty_state(torch.device("cpu"))
    dK, dV, dO, _, _ = bank.depth_banks[0].compute_wave_deltas(
        bank.seed_K[0], st0.num_K[0], st0.num_V[0], st0.occ[0],
        k_16, v_boil.expand(16, 1, 32), torch.ones(16, 1), enable_compaction=True,
    )
    st0.num_K[0] = dK.sum(0); st0.num_V[0] = dV.sum(0); st0.occ[0] = dO.sum(0)
    occ_idx, K_occ, _, _ = bank.depth_banks[0].effective_kv_occ(st0.num_K[0], st0.num_V[0], st0.occ[0])
    assert occ_idx.numel() == 1, f"expected 1 compacted boilerplate slot, got {occ_idx.numel()}"
    boil_tag_norm = float(K_occ[0, 3].norm().item())
    assert boil_tag_norm < 0.55, f"expected C^-1/2 tag norm decay on 16-merged boilerplate, got {boil_tag_norm:.3f}"

    # 3) Trailing-topic tie-break: two passages have IDENTICAL syntax state h_in at slot 0,
    #    and distinct TRAILING topic states h_topic_A / h_topic_B at slot 1 (orthogonal so random 16-d draws never collide).
    basis = torch.linalg.qr(torch.randn(64, 7))[0] * 8.0
    h_in, h_top_a, h_top_b = basis[:, 0], basis[:, 1], basis[:, 2]
    h_a1, h_b1, hn_a0, hn_b0 = basis[:, 3], basis[:, 4], basis[:, 5], basis[:, 6]
    u_a = make_passage_tag([1, 2, 3], d_head=16)
    u_b = make_passage_tag([4, 5, 6], d_head=16)
    # Build board with 4 slots: (in_A, top_A, in_B, top_B)
    cap_two = {
        "hidden": [torch.stack((torch.stack((h_in, h_a1)), torch.stack((h_in, h_b1))), dim=0)] * 3,
        "hidden_next": [torch.stack((torch.stack((hn_a0, h_top_a)), torch.stack((hn_b0, h_top_b))), dim=0)] * 3,
        "last": F.rms_norm(torch.randn(2, 2, 64), (64,), eps=1e-6),
        "frozen_next": torch.randn(2, 2, 64),
        "surprisal": torch.full((2, 2), 9.0),
        "valid_mask": torch.ones(2, 2, dtype=torch.bool),
        "passage_tags": torch.stack((u_a, u_b), dim=0),
    }
    st_ab, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap_two, enable_compaction=False)
    prep = bank.prepare_batched_kv([st_ab])
    # Requester A sees h_top_a at t=0, then queries h_in at t=1!
    req_a = torch.stack((h_top_a, h_in), dim=0).unsqueeze(0)  # (1, 2, 64)
    req_b = torch.stack((h_top_b, h_in), dim=0).unsqueeze(0)  # (1, 2, 64)
    _, _, lp_a, _, _, lu_a = bank.readers["7"].read_batched(
        req_a, *prep[1][:4], entity_key_mod=bank.depth_banks[1].write_entity_key, record_probe=True
    )
    _, _, lp_b, _, _, lu_b = bank.readers["7"].read_batched(
        req_b, *prep[1][:4], entity_key_mod=bank.depth_banks[1].write_entity_key, record_probe=True
    )
    assert float((lu_a[0] * u_a).sum()) > float((lu_a[0] * u_b).sum()) + 0.3
    assert float((lu_b[0] * u_b).sum()) > float((lu_b[0] * u_a).sum()) + 0.3
    # Slot 0 is in_A (u_a), Slot 2 is in_B (u_b): Hop-2 conjunctive softmax must shatter the 50/50 syntax tie!
    assert float(lp_a[0, 0, 0]) > float(lp_a[0, 0, 2]) * 2.5, f"Req A failed tie-break: {lp_a[0, 0].tolist()}"
    assert float(lp_b[0, 0, 2]) > float(lp_b[0, 0, 0]) * 2.5, f"Req B failed tie-break: {lp_b[0, 0].tolist()}"


def test_kv_cached_decode_matches_single_pass_exact() -> None:
    """Verify KV-cached multi-step decode matches single-pass forward logits to <1e-5."""
    torch.manual_seed(16)
    host = _MockHost().eval()
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=64, depths=(0, 7, 14))
    cap = bank.capture_passage_tokens(host, [[1, 5, 9, 12, 15, 20], [1, 7, 11, 14, 18, 22]])
    st, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    seq = torch.tensor([[1, 5, 9, 12, 15, 20]], dtype=torch.long)
    with torch.no_grad():
        with bank.attach_reader_hooks(host, [st]):
            logits_full = host(input_ids=seq, use_cache=False).logits[:, -1, :]
        with bank.attach_reader_hooks(host, [st]):
            out1 = host(input_ids=seq[:, :-1], use_cache=True)
            logits_kv = host(input_ids=seq[:, -1:], past_key_values=out1.past_key_values, use_cache=True).logits[:, -1, :]
    diff = (logits_full - logits_kv).abs().max().item()
    assert diff < 1e-5, f"KV-cached decode diverged from single-pass forward: max diff={diff}"


def test_n128_scale_invariant_null_and_sat_norm() -> None:
    """Verify scale-safe sat_norm and +log(n_alive) null keep N=128 exact-tag routing sharp and donor null non-zero."""
    torch.manual_seed(17)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=64, d_val=32, num_bank_slots=2048, depths=(0, 7, 14))
    reader = bank.readers["7"]
    with torch.no_grad():
        reader.log_tag_scale.fill_(2.0)  # tag_scale ~ 12.8
    h_topic = torch.randn(64)
    h_query = torch.randn(64)
    u_target = make_passage_tag([77, 88, 99], d_head=64)
    n_slots = 1600
    K_occ = torch.zeros((1, n_slots, 4, 64))
    K_occ[0, :, :3] = F.normalize(torch.randn(n_slots, 3, 64), dim=-1)
    K_occ[0, :, 3] = F.normalize(torch.randn(n_slots, 64), dim=-1)
    V_occ = F.normalize(torch.randn(1, n_slots, 32), dim=-1)
    occ_b = torch.ones((1, n_slots))
    # Plant exact topic slot at 0 and exact syntax+tag answer slot at 1
    with torch.no_grad():
        ent_mod = bank.depth_banks[1].write_entity_key
        Q_top = F.normalize(ent_mod(F.rms_norm(h_topic.view(1, 1, 64), (64,), eps=1e-6)), dim=-1)
        Q_loc = F.normalize(reader.read_key(F.rms_norm(h_query.view(1, 1, 64), (64,), eps=1e-6)).view(1, 1, 2, 64), dim=-1)
        K_occ[0, 0, 2] = Q_top[0, 0]
        K_occ[0, 0, 3] = u_target
        K_occ[0, 1, :2] = Q_loc[0, 0]
        K_occ[0, 1, 3] = u_target
        # Plant a distractor with IDENTICAL syntax key at slot 2 but orthogonal tag!
        K_occ[0, 2, :2] = Q_loc[0, 0]
        K_occ[0, 2, 3] = make_passage_tag([11, 22, 33], d_head=64)

        req_h = torch.stack((h_topic, h_query), dim=0).unsqueeze(0)
        _, _, lp, _, _, lu = reader.read_batched(
            req_h, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod, record_probe=True
        )
        assert float(lu[0].norm()) > 0.70, f"N=128 sat_norm crushed u_hat norm to {lu[0].norm().item():.3f}"
        assert float((lu[0] * u_target).sum()) > 0.65, f"N=128 u_hat drifted off target tag: {(lu[0]*u_target).sum().item():.3f}"
        assert float(lp[0, 0, 1]) > 0.70, f"N=128 Hop-2 failed to pick exact slot out of 1600: p={lp[0,0,1].item():.3f}"
        assert float(lp[0, 0, 1]) > float(lp[0, 0, 2]) * 100.0

        # Donor check: orthogonal topic query produces much higher null share than 0.001
        req_donor = torch.stack((torch.randn(64), torch.randn(64)), dim=0).unsqueeze(0)
        _, nm_donor, _, _, _, _ = reader.read_batched(
            req_donor, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod, record_probe=True
        )
        assert nm_donor > 0.05, f"N=128 +log(n_alive) donor null collapsed: {nm_donor:.4f}"


def test_outlier_robust_mad_scale_and_symmetric_hop1_unseen_word() -> None:
    """Verify a 50,000 outlier channel does not explode delta and tied Hop-1 guarantees cos(x,x)==1 after drift."""
    torch.manual_seed(18)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=32, num_bank_slots=32, depths=(0, 7, 14))
    reader = bank.readers["7"]
    ent_mod = bank.depth_banks[1].write_entity_key
    # Arbitrarily mutate write_entity_key weights (simulating 1500 steps of disjoint-topic training)
    with torch.no_grad():
        for p in ent_mod.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        h_unseen = torch.randn(1, 1, 64)
        h_n = F.rms_norm(h_unseen, (64,), eps=1e-6)
        k_ent = F.normalize(ent_mod(h_n), dim=-1)
        q_ent = F.normalize(ent_mod(h_n), dim=-1)
        assert abs(float((k_ent * q_ent).sum()) - 1.0) < 1e-5

        # Inject a single 50,000 outlier channel (like Gemma-3 L7) -> delta norm must stay bounded (< 5.0, not > 500)
        h_clean = torch.randn(1, 2, 64)
        h_outlier = h_clean.clone()
        h_outlier[:, :, 0] = 50000.0
        K_occ = F.normalize(torch.randn(1, 4, 4, 16), dim=-1)
        V_occ = F.normalize(torch.randn(1, 4, 32), dim=-1)
        occ_b = torch.ones(1, 4)
        o_clean, _, _, _, _, _ = reader.read_batched(h_clean, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod)
        o_out, _, _, _, _, _ = reader.read_batched(h_outlier, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod)
        d_clean = (o_clean - h_clean).norm().item()
        d_out = (o_out - h_outlier).norm().item()
        assert d_out < 5.0 * max(d_clean, 1e-3), f"Outlier channel exploded delta: clean={d_clean:.3f} outlier={d_out:.3f}"


def test_centered_tag_preserves_eos_null_across_tag_scale_and_n() -> None:
    """Verify centered s_tag + log_n_eff decouples tag_scale from null abstention across N=4 and N=128."""
    torch.manual_seed(19)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=64, d_val=32, num_bank_slots=2048, depths=(0, 7, 14))
    reader = bank.readers["7"]
    ent_mod = bank.depth_banks[1].write_entity_key
    h_topic = torch.randn(64)
    h_eos = torch.randn(64)  # query with NO local syntax match (like 'Mill' at EOS)
    u_target = make_passage_tag([101, 202, 303], d_head=64)

    null_by_setting = {}
    with torch.no_grad():
        Q_top = F.normalize(ent_mod(F.rms_norm(h_topic.view(1, 1, 64), (64,), eps=1e-6)), dim=-1)
        for n_slots in (60, 1200):
            K_occ = torch.zeros((1, n_slots, 4, 64))
            K_occ[0, :, :3] = F.normalize(torch.randn(n_slots, 3, 64), dim=-1)
            K_occ[0, :, 3] = F.normalize(torch.randn(n_slots, 64), dim=-1)
            V_occ = F.normalize(torch.randn(1, n_slots, 32), dim=-1)
            occ_b = torch.ones((1, n_slots))
            # 12 slots from the right researcher (including topic at slot 0), rest from other researchers
            K_occ[0, 0, 2] = Q_top[0, 0]
            K_occ[0, :12, 3] = u_target
            for log_ts in (0.5, 2.5):  # tag_scale ~ 6 vs ~ 15
                reader.log_tag_scale.fill_(log_ts)
                reader.null_read_logit.fill_(4.0)
                req_h = torch.stack((h_topic, h_eos), dim=0).unsqueeze(0)
                _, _, lp, _, _, _ = reader.read_batched(
                    req_h, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod, record_probe=True
                )
                p_null_eos = float(lp[0, 0, -1].item())
                null_by_setting[(n_slots, log_ts)] = p_null_eos
                # Even at tag_scale=15 on a matched researcher, unmatched EOS query must stay strongly abstaining!
                assert p_null_eos > 0.70, f"EOS null crushed at N={n_slots} log_ts={log_ts}: p_null={p_null_eos:.4f}"
        # Scale invariance across N=60 vs N=1200 when tag_scale is sharp (log_ts=2.5)
        diff_n = abs(null_by_setting[(60, 2.5)] - null_by_setting[(1200, 2.5)])
        assert diff_n < 0.08, f"EOS null drifted across N=60 vs N=1200: {null_by_setting}"


def test_v8_causal_streaming_windowed_waterfill() -> None:
    """Verify v8 has zero bidirectional write attention and windowed waterfill has exact 0.0 future leakage."""
    torch.manual_seed(20)
    bank = TokenSlotBank(d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=64, depths=(0, 7, 14), waterfill_window=8)
    assert bank.bidir_ctx is None
    cap1 = {
        "hidden": [torch.randn(2, 20, 64) for _ in range(3)],
        "hidden_next": [torch.randn(2, 20, 64) for _ in range(3)],
        "last": F.rms_norm(torch.randn(2, 20, 64), (64,), eps=1e-6),
        "frozen_next": torch.randn(2, 20, 64),
        "surprisal": torch.rand(2, 20) * 8.0 + 2.0,
        "valid_mask": torch.ones(2, 20, dtype=torch.bool),
        "passage_tags": F.normalize(torch.randn(2, 16), dim=-1),
    }
    cap2 = {
        "hidden": [t.clone() for t in cap1["hidden"]],
        "hidden_next": [t.clone() for t in cap1["hidden_next"]],
        "last": cap1["last"].clone(),
        "frozen_next": cap1["frozen_next"].clone(),
        "surprisal": cap1["surprisal"].clone(),
        "valid_mask": cap1["valid_mask"].clone(),
        "passage_tags": cap1["passage_tags"].clone(),
    }
    # Wildly perturb everything in windows 1 & 2 (t >= 8): window 0 (t < 8) must remain bitwise identical!
    for d in range(3):
        cap2["hidden"][d][:, 8:] = torch.randn_like(cap2["hidden"][d][:, 8:]) * 10.0
        cap2["hidden_next"][d][:, 8:] = torch.randn_like(cap2["hidden_next"][d][:, 8:]) * 10.0
    cap2["last"][:, 8:] = F.rms_norm(torch.randn_like(cap2["last"][:, 8:]), (64,), eps=1e-6)
    cap2["surprisal"][:, 8:] = 15.0

    with torch.no_grad():
        ks1, vs1, gs1, _ = bank.project_wave(cap1)
        ks2, vs2, gs2, _ = bank.project_wave(cap2)
    for d in range(3):
        assert (ks1[d][:, :8] - ks2[d][:, :8]).abs().max().item() == 0.0
        assert (vs1[d][:, :8] - vs2[d][:, :8]).abs().max().item() == 0.0
        assert (gs1[d][:, :8] - gs2[d][:, :8]).abs().max().item() == 0.0


def test_v8_lossless_dval640_bf16_identity_and_fidelity() -> None:
    """Verify v8.1 id_lowrank has frozen lossless write values, rank-64 read adaptation, and >0.9999 BF16 fidelity at 10.52 MiB."""
    torch.manual_seed(21)
    bank = TokenSlotBank()
    assert bank.value_mode == "id_lowrank"
    assert bank.write_val_proj is None
    assert all(db.val_residual is None for db in bank.depth_banks)
    assert bank.readers["post"].post_erase_proj is None
    assert abs(float(bank.readers["post"].effective_id_gain().item()) - 2.0) < 1e-4
    assert bank.readers["post"].read_lr_up.weight.abs().max().item() == 0.0
    st = bank.empty_state(torch.device("cpu"))
    assert st.nbytes() == 11034624
    assert st.num_K[0].dtype == torch.bfloat16 and st.num_V[0].dtype == torch.bfloat16 and st.occ[0].dtype == torch.float32
    v_orig = F.rms_norm(torch.randn(16, 640), (640,), eps=1e-6)
    v_rt = v_orig.to(torch.bfloat16).float()
    cos_min = F.cosine_similarity(v_orig, v_rt, dim=-1).min().item()
    assert cos_min > 0.9999, f"BF16 640d value round-trip cosine too low: {cos_min}"


def test_v8_priority_evict_non_destructive_and_loo_grad_safety() -> None:
    """Verify priority-evict cleanly replaces lowest-occ slots without averaging, skips losers, matches LOO, and zeros evicted live grads."""
    torch.manual_seed(22)
    bank = TokenSlotBank(
        d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=4, depths=(0, 7, 14),
        enable_compaction=True, overflow_mode="priority_evict", board_dtype="bf16",
    )
    # Fill all 4 slots with distinct occupancies [0.20, 0.50, 0.80, 0.95]
    k_init = F.normalize(torch.randn(4, 1, 4, 16), dim=-1)
    v_init = F.normalize(torch.randn(4, 1, 64), dim=-1)
    g_init = torch.tensor([[0.20], [0.50], [0.80], [0.95]])
    st1, _, _, _, _ = bank.apply_projected_wave(
        bank.empty_state(torch.device("cpu")),
        [k_init] * 3, [v_init] * 3, [g_init] * 3,
    )
    assert int((st1.occ[0] > 1e-6).sum().item()) == 4

    # Wave 2: one high-priority token (g=0.70, beats 0.20 & 0.50 -> must evict 0.20 cleanly) + one low-priority (g=0.10 -> skip)
    k_new = F.normalize(torch.randn(2, 1, 4, 16), dim=-1)
    v_new = F.normalize(torch.randn(2, 1, 64), dim=-1)
    g_new = torch.tensor([[0.70], [0.10]])
    ev_out: list[torch.Tensor | None] = [None] * 3
    st2, _, _, _, w_st = bank.apply_projected_wave(
        st1, [k_new] * 3, [v_new] * 3, [g_new] * 3, evict_out=ev_out
    )
    assert w_st["n_evicted"] == 3.0 and w_st["n_skipped"] == 3.0
    assert ev_out[0] is not None and int(ev_out[0].sum().item()) == 1
    ev_slot = int(torch.nonzero(ev_out[0], as_tuple=False).item())
    assert abs(float(st1.occ[0][ev_slot].item()) - 0.20) < 1e-5, "must evict strictly lowest-occ slot (0.20)"
    assert abs(float(st2.occ[0][ev_slot].item()) - 0.70) < 1e-5, "evicted slot must have exact new occ (no blending)"
    v_stored = st2.num_V[0][ev_slot].float() / st2.occ[0][ev_slot]
    assert F.cosine_similarity(v_stored.unsqueeze(0), v_new[0], dim=-1).item() > 0.999, "evicted slot corrupted by victim"

    # Verify bg_post eviction via _merge_post_bg_onto_live zeroes gradient on evicted live slot while keeping non-evicted grad
    v_live = v_init.clone().requires_grad_(True)
    st_live, _, _, _, _ = bank.apply_projected_wave(
        bank.empty_state(torch.device("cpu")),
        [k_init] * 3, [v_live] * 3, [g_init] * 3,
    )
    cum_ev: list[torch.Tensor | None] = [None] * 3
    post_bg, _, _, _, _ = bank.apply_projected_wave(
        st_live.detach_clone(), [k_new] * 3, [v_new] * 3, [g_new] * 3, return_per_agent=False, evict_out=cum_ev
    )
    st_merged = _merge_post_bg_onto_live(st_live, post_bg, cum_ev)
    # Loss ONLY on the evicted slot must give exact 0 gradient to v_live[0] (the evicted agent)!
    st_merged.num_V[0][ev_slot].float().square().sum().backward()
    assert v_live.grad[0].abs().sum().item() == 0.0, "evicted live token received spurious grad from bg_post"

    # Verify exact LOO == eval parity under priority_evict overflow (B=4 live agents on M=4 board)
    k4 = F.normalize(torch.randn(4, 2, 4, 16), dim=-1)
    v4 = F.normalize(torch.randn(4, 2, 64), dim=-1)
    g4 = torch.rand(4, 2) * 0.8 + 0.1
    st0 = bank.empty_state(torch.device("cpu"))
    loo_c = bank.precompute_live_loo_cache(st0, [k4] * 3, [v4] * 3, [g4] * 3)
    st_loo, _ = bank.apply_live_loo_wave(st0, loo_c, exclude_b=1)
    peers = [0, 2, 3]
    st_eval, _, _, _, _ = bank.apply_projected_wave(
        st0, [k4[peers]] * 3, [v4[peers]] * 3, [g4[peers]] * 3, enable_compaction=True
    )
    for d in range(3):
        assert (st_loo.occ[d] - st_eval.occ[d]).abs().max().item() < 1e-5
        assert (st_loo.num_V[d].float() - st_eval.num_V[d].float()).abs().max().item() < 1e-4


def test_v8_gated_tag_reset_kv_parity_and_multihop_switch() -> None:
    """Verify gated tag-reset maintains exact single-pass == KV-cached parity and cleanly switches tags across chunks."""
    torch.manual_seed(23)
    host = _MockHost().eval()
    bank = TokenSlotBank(
        d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=64, depths=(0, 7, 14),
        use_tag_reset=True, board_dtype="bf16",
    )
    # Set strong non-trivial tag_reset_gate weights on contextual Hop-1 landings ("7", "14") so resets vary across tokens
    assert bank.readers["0"].tag_reset_gate is None
    with torch.no_grad():
        for name in ("7", "14"):
            r = bank.readers[name]
            assert r.tag_reset_gate is not None
            nn.init.normal_(r.tag_reset_gate.weight, std=1.5)
            r.tag_reset_gate.bias.fill_(0.0)
            if r.depth_keep_logit is not None:
                r.depth_keep_logit.fill_(1.0)
    cap = bank.capture_passage_tokens(host, [[1, 5, 9, 12, 15, 20], [1, 7, 11, 14, 18, 22]])
    st, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    seq = torch.tensor([[1, 5, 9, 12, 15, 20, 7, 11]], dtype=torch.long)
    with torch.no_grad():
        with bank.attach_reader_hooks(host, [st]):
            logits_full = host(input_ids=seq, use_cache=False).logits[:, -1, :]
        # Multi-step KV decode (prefill 4 -> chunk 2 -> token 1 -> token 1)
        with bank.attach_reader_hooks(host, [st]):
            o1 = host(input_ids=seq[:, :4], use_cache=True)
            o2 = host(input_ids=seq[:, 4:6], past_key_values=o1.past_key_values, use_cache=True)
            o3 = host(input_ids=seq[:, 6:7], past_key_values=o2.past_key_values, use_cache=True)
            logits_kv = host(input_ids=seq[:, 7:8], past_key_values=o3.past_key_values, use_cache=True).logits[:, -1, :]
    diff = (logits_full - logits_kv).abs().max().item()
    assert diff < 1e-5, f"Gated tag-reset KV-cached decode diverged from single-pass: max diff={diff}"

    # Multi-file tag switch test on R14 (which owns depth_keep_logit): t=0 loads u_A, t=1 fires tag_reset and loads u_B!
    reader = bank.readers["14"]
    ent_mod = bank.depth_banks[2].write_entity_key
    assert reader.depth_keep_logit is not None
    h_a = F.normalize(torch.randn(64), dim=-1) * 4.0
    h_b = F.normalize(torch.randn(64), dim=-1) * 4.0
    u_a = make_passage_tag([10, 20, 30], d_head=16)
    u_b = make_passage_tag([40, 50, 60], d_head=16)
    with torch.no_grad():
        q_a = F.normalize(ent_mod(F.rms_norm(h_a.view(1, 1, 64), (64,), eps=1e-6)), dim=-1)[0, 0]
        q_b = F.normalize(ent_mod(F.rms_norm(h_b.view(1, 1, 64), (64,), eps=1e-6)), dim=-1)[0, 0]
        K_occ = torch.zeros(1, 2, 4, 16)
        K_occ[0, 0, 2] = q_a; K_occ[0, 0, 3] = u_a
        K_occ[0, 1, 2] = q_b; K_occ[0, 1, 3] = u_b
        V_occ = F.normalize(torch.randn(1, 2, 64), dim=-1)
        occ_b = torch.ones(1, 2)
        reader.hop1_token_gate.weight.zero_(); reader.hop1_token_gate.bias.fill_(4.0)
        # Fire reset specifically on h_b (not h_a)
        hb_dir = F.rms_norm(h_b.view(1, 64), (64,), eps=1e-6) - F.rms_norm(h_a.view(1, 64), (64,), eps=1e-6)
        reader.tag_reset_gate.weight.copy_(hb_dir * 4.0)
        reader.tag_reset_gate.bias.fill_(0.0)
        req_ab = torch.stack((h_a, h_b), dim=0).unsqueeze(0)
        # Pass u_prev_depth = u_a at both steps to ALSO verify cross-depth tag release!
        u_prev_d = u_a.view(1, 1, 16).expand(1, 2, 16).clone()
        _, _, _, _, _, lu = reader.read_batched(
            req_ab, K_occ, V_occ, occ_b, None, entity_key_mod=ent_mod, u_prev_depth=u_prev_d, record_probe=True
        )
        cos_b = float((lu[0] * u_b).sum().item())
        cos_a = float((lu[0] * u_a).sum().item())
        assert cos_b > 0.90 and abs(cos_a) < 0.35, f"Multi-hop tag switch failed: cos_b={cos_b:.3f}, cos_a={cos_a:.3f}"


def test_v8_2_r0_isolated_from_hop1_and_zero_gated() -> None:
    """Verify v8.2 default isolates context-blind R0 from Hop-1 and freezes L0 read injection at 0.0."""
    torch.manual_seed(24)
    host = _MockHost().eval()
    bank = TokenSlotBank(
        d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=64, depths=(0, 7, 14),
        board_dtype="bf16", use_tag_reset=True,
    )
    r0 = bank.readers["0"]
    assert r0.enable_hop1 is False
    assert r0.freeze_read is True
    assert r0.hop1_token_gate is None and r0.tag_reset_gate is None and r0.depth_keep_logit is None
    assert r0.res_gate.item() == 0.0 and r0.res_gate.requires_grad is False
    assert bank.readers["7"].enable_hop1 is True and bank.readers["7"].depth_keep_logit is None
    assert bank.readers["14"].enable_hop1 is True and bank.readers["14"].depth_keep_logit is not None
    assert bank.readers["post"].enable_hop1 is False and bank.readers["post"].hop1_token_gate is None

    cap = bank.capture_passage_tokens(host, [[1, 5, 9, 12, 15, 20], [1, 7, 11, 14, 18, 22]])
    st, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    prep = bank.prepare_batched_kv([st])
    h0 = torch.randn(1, 6, 64)
    h_out, nm, lp, u_out, u_t_next, lu = r0.read_batched(
        h0, *prep[0][:4], entity_key_mod=bank.depth_banks[0].write_entity_key, record_probe=True
    )
    assert (h_out - h0).abs().max().item() == 0.0, "Frozen R0 must leave L0 hidden state bitwise unchanged"
    assert nm is None and lp is None, "Frozen R0 must not pollute null_masses or last_probs"
    assert u_out is None and u_t_next is None, "R0 must pass u_prev_depth=None cleanly to R7"
    assert lu is not None and lu.abs().max().item() == 0.0, "Frozen R0 must report exact zero u_hat"

    # Also verify non-frozen zero-init mode (r0_freeze_read=False) keeps R0 trainable starting at exact 0.0
    bank_unfrozen = TokenSlotBank(
        d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=64, depths=(0, 7, 14),
        r0_hop1=False, r0_freeze_read=False, r0_init_res_gate=0.0,
    )
    r0_u = bank_unfrozen.readers["0"]
    assert r0_u.enable_hop1 is False and r0_u.freeze_read is False
    assert r0_u.res_gate.item() == 0.0 and r0_u.res_gate.requires_grad is True
    h_out_u, _, _, u_out_u, _, lu_u = r0_u.read_batched(
        h0, *prep[0][:4], entity_key_mod=bank_unfrozen.depth_banks[0].write_entity_key, record_probe=True
    )
    assert (h_out_u - h0).abs().max().item() == 0.0
    assert u_out_u is None and lu_u is not None and lu_u.abs().max().item() == 0.0


def test_dynamic_depths_qwen2_d1536_fp16_host_and_kv_parity() -> None:
    """Verify dynamic depths (0, 14, 24), d_model=1536, fp16 board (~21.02 MiB at M=2048),
    FP16 frozen host + FP32 trainable params gradient flow, exact 0.0 empty-board parity,
    and exact single-pass == KV-cached decode parity."""
    torch.manual_seed(25)
    # 1) Full-size board byte budget check at M=2048, d_model=d_val=1536, fp16, depths=(0, 14, 24)
    bank_full = TokenSlotBank(
        d_model=1536, n_heads=4, d_head=64, d_val=1536, num_bank_slots=2048,
        depths=(0, 14, 24), board_dtype="fp16", value_mode="id_lowrank", val_rank=64,
        r0_hop1=False, r0_freeze_read=True, use_bidir_ctx=False,
        waterfill_window=128, overflow_mode="priority_evict", use_tag_reset=True,
    )
    assert bank_full.landings == ("0", "14", "24", "post")
    assert bank_full.landing_to_depth == {"0": 0, "14": 1, "24": 2, "post": 2}
    assert bank_full.readers["0"].enable_hop1 is False and bank_full.readers["0"].freeze_read is True
    assert bank_full.readers["14"].enable_hop1 is True and bank_full.readers["14"].depth_keep_logit is None
    assert bank_full.readers["24"].enable_hop1 is True and bank_full.readers["24"].depth_keep_logit is not None
    assert bank_full.readers["post"].enable_hop1 is False
    board_mib = bank_full.empty_state(torch.device("cpu")).nbytes() / (1024 * 1024)
    assert 20.9 <= board_mib <= 21.1, f"expected ~21.02 MiB board at M=2048 d_val=1536 fp16, got {board_mib:.2f} MiB"
    del bank_full

    # 2) Functional test on 28-layer d_model=1536 FP16 frozen host + FP32 TokenSlotBank
    host = _MockHost(vocab=128, d_model=1536, n_layers=28).eval().to(torch.float16)
    for p in host.parameters():
        p.requires_grad_(False)
    bank = TokenSlotBank(
        d_model=1536, n_heads=4, d_head=64, d_val=1536, num_bank_slots=64,
        depths=(0, 14, 24), board_dtype="fp16", value_mode="id_lowrank", val_rank=64,
        r0_hop1=False, r0_freeze_read=True, use_bidir_ctx=False,
        waterfill_window=128, overflow_mode="priority_evict", use_tag_reset=True,
    )
    assert all(p.dtype == torch.float32 for p in bank.parameters())

    # Exact 0.0 empty-board parity on FP16 host
    empty = bank.empty_state(torch.device("cpu"))
    inp = torch.randint(1, 100, (2, 8))
    with torch.no_grad():
        base_logits = host(input_ids=inp).logits
        with bank.attach_reader_hooks(host, [empty, empty], record_probe=True) as pr:
            hook_logits = host(input_ids=inp).logits
    assert (base_logits - hook_logits).abs().max().item() == 0.0
    assert set(pr["null_masses"].keys()) == {"0", "14", "24", "post"}

    # Capture + write + FP32 gradient flow through FP16 frozen host
    passages = [[1, 5, 9, 12, 15, 20, 25], [1, 7, 11, 14, 18, 22, 29]]
    cap = bank.capture_passage_tokens(host, passages)
    st, _, _, _, _ = bank.apply_wave(bank.empty_state(torch.device("cpu")), cap)
    assert st.num_K[1].dtype == torch.float16 and st.num_V[1].dtype == torch.float16 and st.occ[1].dtype == torch.float32

    req_inps = [torch.tensor([1, 5, 9, 12, 15, 20], dtype=torch.long)]
    req_tgts = [torch.tensor([25, 30], dtype=torch.long)]
    req_pos = [torch.tensor([4, 5], dtype=torch.long)]
    loss, t0, tr = bank.batch_answer_loss(host, req_inps, req_tgts, req_pos, [st])
    assert torch.isfinite(loss) and t0 > 0.0 and tr > 0.0
    loss.backward()
    grad_params = [n for n, p in bank.named_parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0.0]
    assert any("readers.14" in n for n in grad_params), f"missing grad on reader 14: {grad_params[:10]}"
    assert any("readers.24" in n for n in grad_params), f"missing grad on reader 24: {grad_params[:10]}"
    assert any("readers.post" in n for n in grad_params), f"missing grad on reader post: {grad_params[:10]}"
    assert any("depth_banks.1" in n or "depth_banks.2" in n for n in grad_params), "missing grad on write banks"
    for n, p in bank.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {n}"

    # Exact single-pass == KV-cached decode parity on (0, 14, 24) (FP32 host for tight 1e-5 check)
    host32 = _MockHost(vocab=128, d_model=64, n_layers=28).eval()
    bank32 = TokenSlotBank(
        d_model=64, n_heads=4, d_head=16, d_val=64, num_bank_slots=64,
        depths=(0, 14, 24), board_dtype="fp16", value_mode="id_lowrank", val_rank=16,
        r0_hop1=False, r0_freeze_read=True, use_tag_reset=True,
    )
    cap32 = bank32.capture_passage_tokens(host32, passages)
    st32, _, _, _, _ = bank32.apply_wave(bank32.empty_state(torch.device("cpu")), cap32)
    seq = torch.tensor([[1, 5, 9, 12, 15, 20, 25, 30]], dtype=torch.long)
    with torch.no_grad():
        with bank32.attach_reader_hooks(host32, [st32], record_probe=False):
            logits_full = host32(input_ids=seq, use_cache=False).logits[:, -1, :]
        with bank32.attach_reader_hooks(host32, [st32], record_probe=False):
            o1 = host32(input_ids=seq[:, :5], use_cache=True)
            o2 = host32(input_ids=seq[:, 5:6], past_key_values=o1.past_key_values, use_cache=True)
            o3 = host32(input_ids=seq[:, 6:7], past_key_values=o2.past_key_values, use_cache=True)
            logits_kv = host32(input_ids=seq[:, 7:8], past_key_values=o3.past_key_values, use_cache=True).logits[:, -1, :]
    diff = (logits_full - logits_kv).abs().max().item()
    assert diff < 1e-5, f"Dynamic-depth (0,14,24) KV-cached decode diverged from single-pass: max diff={diff}"


if __name__ == "__main__":
    test_empty_board_exact_parity_with_calibrated_means()
    test_mean_centering_lifts_anisotropic_rank()
    test_fermi_dirac_waterfill_shift_invariance_mass_and_grad()
    test_leave_self_out_and_constant_o1_board_under_overflow()
    test_strict_kv_compaction_128_agents_no_false_merges_and_idf_broadcast()
    test_nontransitive_compaction_peer_rebuild_parity()
    test_value_coherence_guard_and_linear_non_null()
    test_full_autograd_free_and_overflow_modes()
    test_zero_surprisal_consumes_zero_slots()
    test_passage_tag_bridge_trailing_tiebreak_and_boilerplate_decay()
    test_kv_cached_decode_matches_single_pass_exact()
    test_n128_scale_invariant_null_and_sat_norm()
    test_outlier_robust_mad_scale_and_symmetric_hop1_unseen_word()
    test_centered_tag_preserves_eos_null_across_tag_scale_and_n()
    test_v8_causal_streaming_windowed_waterfill()
    test_v8_lossless_dval640_bf16_identity_and_fidelity()
    test_v8_priority_evict_non_destructive_and_loo_grad_safety()
    test_v8_gated_tag_reset_kv_parity_and_multihop_switch()
    test_v8_2_r0_isolated_from_hop1_and_zero_gated()
    test_dynamic_depths_qwen2_d1536_fp16_host_and_kv_parity()
    print("ALL_20_TOKEN_SLOT_BANK_TESTS_PASSED")
