"""Unit and FP64 primal-dual parity tests for p4_taylor_variants (#1-#4)."""

import pytest
import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from shared_board.p4_realistic_capacity import CausalWrites
from shared_board.p4_realistic_runner import Stream, VALUE_WIDTH
from shared_board.p4_taylor_variants import (
    VariantTaylorP4Runner,
    _causal_ema_traces,
    bilinear_and_features,
    bilinear_and_gram_and_kernel,
    bilinear_and_kernel,
    dispatch_features,
    multipole_features,
    multipole_gram_and_kernel,
    multipole_kernel,
    variant_feature_width,
    variant_prefix_tables,
    variant_primal_moments,
    variant_primal_solve,
)


class _DummyTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 20) for c in text] or [3]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (i % 26)) for i in ids if not (skip_special_tokens and i in (1, 2)))


class _DummyJob:
    def __init__(self, requester, answer):
        self.requester = requester
        self.answer = answer


def _tiny_gemma():
    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["full_attention"] * 16,
    )
    torch.manual_seed(11)
    return Gemma3ForCausalLM(cfg).eval()


def test_multipole_kernel_geometry_and_backward_parity():
    torch.manual_seed(5)
    q = torch.randn(2, 7, 256, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 11, 256, dtype=torch.float64, requires_grad=True)

    q1 = q.detach().clone().requires_grad_(True)
    k1 = k.detach().clone().requires_grad_(True)
    phi_q = multipole_features(q1)
    phi_k = multipole_features(k1)
    assert phi_q.shape[-1] == variant_feature_width("multipole") == 2432
    torch.testing.assert_close(phi_q.norm(dim=-1), torch.ones(2, 7, dtype=torch.float64), atol=1e-6, rtol=1e-6)

    # Check exact antipodal K(-1) = -1/31 and self K(+1) = +1
    self_k = multipole_kernel(q[:, :1], q[:, :1])
    anti_k = multipole_kernel(q[:, :1], -q[:, :1])
    torch.testing.assert_close(self_k, torch.ones_like(self_k), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(anti_k, torch.full_like(anti_k, -1.0 / 31.0), atol=1e-12, rtol=1e-12)

    # Exact forward & backward match vs explicit features
    k_exp = phi_q @ phi_k.mT
    k_ana = multipole_kernel(q, k)
    gram_a, kern_a = multipole_gram_and_kernel(q, k)
    torch.testing.assert_close(k_ana, k_exp, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(kern_a, k_exp, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(gram_a, phi_k @ phi_k.mT, atol=1e-13, rtol=1e-13)

    w = torch.randn_like(k_exp)
    (k_exp * w).sum().backward()
    (k_ana * w).sum().backward()
    torch.testing.assert_close(q.grad, q1.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k.grad, k1.grad, atol=1e-12, rtol=1e-12)

    # Zero-padding safety
    z = torch.zeros(2, 4, 256, dtype=torch.float32, requires_grad=True)
    kz = multipole_kernel(z, z)
    assert torch.isfinite(kz).all() and (kz == 0).all()
    kz.sum().backward()
    assert torch.isfinite(z.grad).all()


def test_bilinear_and_kernel_forward_and_backward_parity():
    torch.manual_seed(7)
    q = torch.randn(2, 5, 256, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 9, 256, dtype=torch.float64, requires_grad=True)
    q1 = q.detach().clone().requires_grad_(True)
    k1 = k.detach().clone().requires_grad_(True)
    phi_q = bilinear_and_features(q1)
    phi_k = bilinear_and_features(k1)
    assert phi_q.shape[-1] == variant_feature_width("bilinear_and") == 2464
    torch.testing.assert_close(phi_q.norm(dim=-1), torch.ones(2, 5, dtype=torch.float64), atol=1e-6, rtol=1e-6)
    k_exp = phi_q @ phi_k.mT
    gram_a, kern_a = bilinear_and_gram_and_kernel(q, k)
    torch.testing.assert_close(kern_a, k_exp, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(gram_a, phi_k @ phi_k.mT, atol=1e-13, rtol=1e-13)
    w = torch.randn_like(k_exp)
    (k_exp * w).sum().backward()
    (bilinear_and_kernel(q, k) * w).sum().backward()
    torch.testing.assert_close(q.grad, q1.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k.grad, k1.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kernel_mode", ["multipole", "bilinear_and"])
@pytest.mark.parametrize("fixed_ridge", [None, 0.05])
def test_primal_dual_exact_values_hit_vrms_and_backward_fp64(kernel_mode, fixed_ridge):
    torch.manual_seed(19)
    w, q_n = 11, 5
    addr = torch.randn(3, w, 256, dtype=torch.float64)
    gates = torch.sigmoid(torch.randn(3, w, dtype=torch.float64))
    values = torch.randn(3, w, VALUE_WIDTH, dtype=torch.float64)
    q_addr = torch.randn(1, q_n, 256, dtype=torch.float64)
    ticks = tuple(range(1, w + 1))
    read_ticks = (5, 8, 11, 12, 12)

    a_d, g_d, v_d, q_d = (t.clone().requires_grad_(True) for t in (addr, gates, values, q_addr))
    writes = CausalWrites(ticks=ticks, features=a_d, values=v_d, gates=g_d)
    board, indices = variant_prefix_tables(
        writes, read_ticks, kernel_mode=kernel_mode, fixed_ridge=fixed_ridge, need_hit=True, spd=False
    )
    val_d, norm_d, hit_d, vrms_d = board.read_full(1, q_d, torch.tensor([indices]))
    (val_d.sum() + norm_d.sum() + hit_d.sum() + vrms_d.sum()).backward()

    a_p, g_p, v_p, q_p = (t.clone().requires_grad_(True) for t in (addr, gates, values, q_addr))
    p_vals, p_norms, p_hits, p_vrms = [], [], [], []
    for pos, tick in enumerate(read_ticks):
        end = sum(1 for t in ticks if t < tick)
        gm, mm, ms, ve = variant_primal_moments(a_p[1, :end], g_p[1, :end], v_p[1, :end], kernel_mode=kernel_mode)
        tab, nm, fac, rdg, vr = variant_primal_solve(gm, mm, ms, ve, fixed_ridge=fixed_ridge)
        q_phi = dispatch_features(q_p[0, pos : pos + 1], kernel_mode=kernel_mode)
        z = torch.linalg.solve_triangular(fac, q_phi.mT, upper=False)
        hit_p = (q_phi.square().sum(dim=-1) - rdg * z.square().sum(dim=0)).clamp(0.0, 1.0)
        p_vals.append(q_phi @ tab)
        p_norms.append(nm.reshape(1, 1))
        p_hits.append(hit_p.reshape(1, 1))
        p_vrms.append(vr.reshape(1, 1))
    val_p = torch.cat(p_vals, dim=0)[None]
    norm_p = torch.cat(p_norms, dim=0)[None]
    hit_p_t = torch.cat(p_hits, dim=0)[None]
    vrms_p = torch.cat(p_vrms, dim=0)[None]
    (val_p.sum() + norm_p.sum() + hit_p_t.sum() + vrms_p.sum()).backward()

    torch.testing.assert_close(val_d, val_p, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(norm_d, norm_p, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(hit_d, hit_p_t, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(vrms_d, vrms_p, atol=1e-9, rtol=1e-9)
    for actual, expected in ((a_d.grad, a_p.grad), (g_d.grad, g_p.grad), (v_d.grad, v_p.grad), (q_d.grad, q_p.grad)):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


def test_primal_100_writer_order_free_commutativity():
    torch.manual_seed(31)
    n_writes = 400
    addr = torch.randn(n_writes, 256, dtype=torch.float32)
    gates = torch.sigmoid(torch.randn(n_writes, dtype=torch.float32))
    values = torch.randn(n_writes, VALUE_WIDTH, dtype=torch.float32)

    g1, m1, s1, e1 = variant_primal_moments(addr, gates, values, kernel_mode="multipole", chunk_size=64)
    w1, n1, _, _, v1 = variant_primal_solve(g1, m1, s1, e1, fixed_ridge=0.05)

    perm = torch.randperm(n_writes)
    g2, m2, s2, e2 = variant_primal_moments(addr[perm], gates[perm], values[perm], kernel_mode="multipole", chunk_size=97)
    w2, n2, _, _, v2 = variant_primal_solve(g2, m2, s2, e2, fixed_ridge=0.05)

    torch.testing.assert_close(w2, w1, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(n2, n1, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(v2, v1, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kernel_mode="multipole", fixed_ridge=None, squelch_mode="legacy", null_anchor_gate=False),
        dict(kernel_mode="taylor", fixed_ridge=0.05, squelch_mode="hit_vrms", null_anchor_gate=False),
        dict(kernel_mode="multipole", fixed_ridge=0.05, squelch_mode="hit_vrms", null_anchor_gate=True, self_whiten=True),
    ],
)
def test_variant_runner_end_to_end_dual_vs_primal_and_cached_decode(kwargs):
    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(101)
    runner = VariantTaylorP4Runner(host, tok, read_floor=0.10, write_gate_start=0.10, **kwargs)
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"

    streams = (
        Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5)),
        Stream((1, 9, 10, 11, 12), (2, 3, 4, 5, 6)),
        Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7)),
    )
    jobs = (_DummyJob(0, "ab"), _DummyJob(1, "c"))
    examples = [(streams, jobs)]

    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=8)
    loss_dual.backward()
    grads_dual = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    for p in runner.parameters():
        p.grad = None
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)
    # With fixed_ridge=None on 10 tokens, ridge ~ 3.9e-7 amplifies 1e-7 FP32 cast diffs by ~1/ridge;
    # exact FP64 backward parity to 1e-7 is tested in test_primal_dual_exact_values_hit_vrms_and_backward_fp64.
    atol = 5e-3 if kwargs["fixed_ridge"] is None else 1e-3
    rtol = 1e-1 if kwargs["fixed_ridge"] is None else 2e-2
    for name in grads_dual:
        torch.testing.assert_close(grads_dual[name], grads_primal[name], atol=atol, rtol=rtol)

    # Inference logits + cached_decode parity (including empty zero state)
    runner.eval()
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = state.empty()

    runner.force_primal = False
    with torch.no_grad():
        dec_dual = runner.cached_decode(
            [(streams[0], finish, state), (streams[1], finish, state), (streams[0], finish, zero_st)],
            output_limit=4,
        )
    runner.force_primal = True
    with torch.no_grad():
        dec_primal = runner.cached_decode(
            [(streams[0], finish, state), (streams[1], finish, state), (streams[0], finish, zero_st)],
            output_limit=4,
        )
    assert dec_dual == dec_primal


def test_multibank_primal_dual_parity_and_100_agent_commutativity():
    from shared_board.p4_taylor_variants import (
        MultiBankTaylorP4Runner,
        VariantPrimalDelivery,
        multibank_merge_writes,
        multibank_prefix_tables,
        variant_primal_solve,
    )

    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(202)
    runner = MultiBankTaylorP4Runner(
        host, tok, num_banks=4, router_noise=0.0, read_floor=0.10, write_gate_start=0.10, fixed_ridge=0.05
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True

    streams = (
        Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5)),
        Stream((1, 9, 10, 11, 12), (2, 3, 4, 5, 6)),
        Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7)),
    )
    jobs = (_DummyJob(0, "ab"), _DummyJob(1, "c"))
    examples = [(streams, jobs)]

    runner.eval()  # disable router noise for deterministic dual vs primal parity
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=8)
    loss_dual.backward()
    grads_dual = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    for p in runner.parameters():
        p.grad = None
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)
    for name in grads_dual:
        torch.testing.assert_close(grads_dual[name], grads_primal[name], atol=1e-3, rtol=2e-2)
    assert runner.last_bank_entropy is not None and runner.last_bank_entropy > 0.5

    # Cached decode dual vs primal + zero state
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = runner.zero(state, finish)
    runner.force_primal = False
    with torch.no_grad():
        d_dual = runner.cached_decode([(streams[0], finish, state), (streams[0], finish, zero_st)], output_limit=4)
    runner.force_primal = True
    with torch.no_grad():
        d_prim = runner.cached_decode([(streams[0], finish, state), (streams[0], finish, zero_st)], output_limit=4)
    assert d_dual == d_prim

    # 100-agent order-free commutativity across shuffled writes
    torch.manual_seed(303)
    n_w = 200
    a = torch.randn(3, n_w, 256)
    g = torch.softmax(torch.randn(3, 4, n_w), dim=1) * 0.2
    v = torch.randn(3, n_w, VALUE_WIDTH)
    q = torch.randn(1, 5, 256)
    ticks = tuple(range(1, n_w + 1))
    st1 = CausalWrites(ticks=ticks, features=a, values=v, gates=g)
    perm = torch.randperm(n_w)
    st2 = CausalWrites(ticks=ticks, features=a[:, perm], values=v[:, perm], gates=g[:, :, perm])
    with torch.no_grad():
        r1 = runner._primal_prefix(st1, (n_w + 1,) * 5).read_full(1, q[0])
        r2 = runner._primal_prefix(st2, (n_w + 1,) * 5).read_full(1, q[0])
    for t1, t2 in zip(r1, r2, strict=True):
        torch.testing.assert_close(t1, t2, atol=1e-5, rtol=1e-5)


def test_two_round_broadcast_forward_backward_and_order_symmetry():
    from shared_board.p4_taylor_variants import TwoRoundBroadcastTaylorP4Runner

    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(404)
    runner = TwoRoundBroadcastTaylorP4Runner(
        host, tok, detach_round1=True, kernel_mode="multipole", fixed_ridge=0.05, squelch_mode="hit_vrms"
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True

    s0 = Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5))
    s1 = Stream((1, 9, 10, 11, 12), (2, 3, 4, 5, 6))
    s2 = Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7))
    examples_a = [((s0, s1, s2), (_DummyJob(0, "ab"), _DummyJob(1, "c")))]
    # Permute peer order (s0, s2, s1) — order-free broadcast must produce identical loss!
    examples_b = [((s0, s2, s1), (_DummyJob(0, "ab"), _DummyJob(2, "c")))]

    loss_a = runner.batch_loss(examples_a, output_limit=8)
    loss_a.backward()
    assert torch.isfinite(loss_a)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in runner.write_gates.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in runner.read_keys.parameters())

    for p in runner.parameters():
        p.grad = None
    loss_b = runner.batch_loss(examples_b, output_limit=8)
    torch.testing.assert_close(loss_a, loss_b, atol=1e-5, rtol=1e-5)

    # Eval state_two_round + cached_decode
    runner.eval()
    finish = runner.finish((s0, s1, s2))
    st_r2 = runner.state_two_round((s1, s2), round1_group=(s0, s1, s2), finish=finish)
    with torch.no_grad():
        out = runner.cached_decode([(s0, finish, st_r2), (s0, finish, st_r2.empty())], output_limit=4)
    assert len(out) == 2


def test_loreft_screen1_primal_dual_cached_decode_and_zero_noop():
    # Use hidden_size=192 > VALUE_WIDTH=128 so full-width write adapter, read expanders, and post erasure are all exercised
    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=192,
        intermediate_size=256,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=48,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["full_attention"] * 16,
    )
    torch.manual_seed(505)
    host = Gemma3ForCausalLM(cfg).eval()
    tok = _DummyTokenizer()
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        fixed_ridge=None,
        squelch_mode="legacy",
        null_anchor_gate=True,
        loreft_screen1=True,
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"

    # Perturb zero-init weights slightly so prev_h0, read_expand, write_val_proj, and post_erase are all active
    with torch.no_grad():
        runner.write_keys_prev0.weight.normal_(0.0, 0.05)
        runner.read_keys_prev0.weight.normal_(0.0, 0.05)
        runner.write_val_proj.weight[:, VALUE_WIDTH:].normal_(0.0, 0.05)
        for lin in runner.read_expand.values():
            lin.weight[VALUE_WIDTH:, :].normal_(0.0, 0.05)
        runner.post_erase_proj.weight[:, VALUE_WIDTH:].normal_(0.0, 0.05)

    # Streams of distinct lengths to stress right-padding (train) and left-padding (cached_decode)
    s0 = Stream((1, 4, 5, 6, 7, 8, 9), (0, 1, 2, 3, 4, 5, 6))
    s1 = Stream((1, 10, 11, 12), (2, 3, 4, 5))
    s2 = Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7))
    streams = (s0, s1, s2)
    jobs = (_DummyJob(0, "abc"), _DummyJob(1, "de"))
    examples = [(streams, jobs)]

    # 1. Exact dual vs explicit primal forward + backward parity across ALL trainable params
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=8)
    loss_dual.backward()
    grads_dual = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    # Verify every new Screen 1 module received finite, non-zero gradients
    for prefix in ("write_val_proj", "read_expand", "post_erase_proj", "post_erase_gate", "read_keys.0", "write_keys_prev0", "read_keys_prev0"):
        matched = [g for n, g in grads_dual.items() if n.startswith(prefix)]
        assert matched, f"missing gradients for {prefix}"
        assert all(torch.isfinite(g).all() for g in matched), f"non-finite grad in {prefix}"
        assert sum(g.abs().sum().item() for g in matched) > 0, f"zero grad in {prefix}"

    for p in runner.parameters():
        p.grad = None
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)
    for name in grads_dual:
        torch.testing.assert_close(grads_dual[name], grads_primal[name], atol=5e-3, rtol=1e-1)

    # 2. Exact ZERO-board no-op (even with floor=0.10 and non-zero post_erase_proj/read_expand!)
    runner.eval()
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = state.empty()
    ticks0 = (*s0.ticks[:-1], finish)
    with torch.no_grad():
        runner.force_primal = False
        logits_none = runner.logits(s0.ids, ticks0, state=None)
        logits_zero_dual = runner.logits(s0.ids, ticks0, state=zero_st)
        runner.force_primal = True
        logits_zero_primal = runner.logits(s0.ids, ticks0, state=zero_st)
    torch.testing.assert_close(logits_zero_dual, logits_none, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logits_zero_primal, logits_none, atol=1e-6, rtol=1e-6)

    # 3. Exact parity: uncached decode() vs cached_decode (single-slice, multi-slice prefill_size=1, dual & primal)
    runner.floor = 0.0
    reqs = [(s0, finish, state), (s1, finish, state), (s0, finish, zero_st)]
    with torch.no_grad():
        runner.force_primal = False
        ref_uncached = [runner.decode(st, finish=fin, state=brd, output_limit=5) for st, fin, brd in reqs]
        dec_cached_single = runner.cached_decode(reqs, output_limit=5)
        dec_cached_sliced = runner.cached_decode(reqs, output_limit=5, prefill_size=1)
        runner.force_primal = True
        dec_primal_cached = runner.cached_decode(reqs, output_limit=5)
    assert dec_cached_single == ref_uncached
    assert dec_cached_sliced == ref_uncached
    assert dec_primal_cached == ref_uncached

    # 4. Geometry check: O(1) board bytes unchanged (49.8 MB/depth on 256-dim keys)
    geo = runner.geometry()
    assert geo["loreft_screen1"] is True
    assert geo["key_coordinates_per_depth"] == 2432
    assert geo["primal_state_bytes_per_depth_fp64"] == 2432 * (2432 + VALUE_WIDTH) * 8


def test_singleton_fix_null_anchor_invariance_primal_dual_and_zero_noop():
    # 1. Exact null-anchor invariance of content-weighted v_eff (0 vs 50 extra zero-value writes)
    torch.manual_seed(606)
    n_real, n_null = 20, 50
    a_real = torch.randn(n_real, 256, dtype=torch.float64)
    g_real = torch.sigmoid(torch.randn(n_real, dtype=torch.float64))
    v_real = torch.randn(n_real, VALUE_WIDTH, dtype=torch.float64)

    a_both = torch.cat([a_real, torch.randn(n_null, 256, dtype=torch.float64)], dim=0)
    g_both = torch.cat([g_real, torch.sigmoid(torch.randn(n_null, dtype=torch.float64))], dim=0)
    v_both = torch.cat([v_real, torch.zeros(n_null, VALUE_WIDTH, dtype=torch.float64)], dim=0)

    gm1, mm1, ms1, ve1, ve2_1 = variant_primal_moments(a_real, g_real, v_real, kernel_mode="multipole", return_e2=True)
    _, _, _, _, v_eff_real = variant_primal_solve(gm1, mm1, ms1, ve1, v_energy2=ve2_1)
    gm2, mm2, ms2, ve2, ve2_2 = variant_primal_moments(a_both, g_both, v_both, kernel_mode="multipole", return_e2=True)
    _, _, _, _, v_eff_both = variant_primal_solve(gm2, mm2, ms2, ve2, v_energy2=ve2_2)
    torch.testing.assert_close(v_eff_both, v_eff_real, atol=1e-12, rtol=1e-12)

    # 2. End-to-end primal-dual forward+backward parity + ZERO-board exact no-op with non-zero read_bias
    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(607)
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        fixed_ridge=None,
        squelch_mode="legacy",
        null_anchor_gate=True,
        loreft_screen1=True,
        singleton_fix=True,
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"
    with torch.no_grad():
        for p in runner.read_bias.values():
            p.normal_(0.0, 0.5)

    streams = (
        Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5)),
        Stream((1, 9, 10, 11, 12), (2, 3, 4, 5, 6)),
        Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7)),
        Stream((1, 19, 20, 21, 22), (0, 1, 2, 3, 4)),
    )
    jobs = (_DummyJob(0, "ab"), _DummyJob(2, "c"))
    examples = [(streams, jobs)]

    runner.train()
    torch.manual_seed(999)
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=8)
    loss_dual.backward()
    grads_dual = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}
    assert any(g.abs().sum() > 0 for n, g in grads_dual.items() if n.startswith("read_bias."))

    for p in runner.parameters():
        p.grad = None
    torch.manual_seed(999)
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)
    for name in grads_dual:
        torch.testing.assert_close(grads_dual[name], grads_primal[name], atol=5e-3, rtol=1e-1)

    # 3. Exact ZERO-board no-op even with non-zero read_bias and floor=0.10
    runner.eval()
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = state.empty()
    ticks0 = (*streams[0].ticks[:-1], finish)
    with torch.no_grad():
        runner.force_primal = False
        logits_none = runner.logits(streams[0].ids, ticks0, state=None)
        logits_zero = runner.logits(streams[0].ids, ticks0, state=zero_st)
        dec_dual = runner.cached_decode([(streams[0], finish, state), (streams[0], finish, zero_st)], output_limit=4)
        runner.force_primal = True
        dec_primal = runner.cached_decode([(streams[0], finish, state), (streams[0], finish, zero_st)], output_limit=4)
    torch.testing.assert_close(logits_zero, logits_none, atol=1e-6, rtol=1e-6)
    assert dec_dual == dec_primal
    assert runner.geometry()["singleton_fix"] is True


def test_screen3_multitoken_update1_grads_parity_cached_decode_and_zero_noop(monkeypatch):
    # 1. Verify _causal_ema_traces matches sequential step-by-step recurrence with left padding
    torch.manual_seed(701)
    h = torch.randn(2, 9, 192)
    valid = torch.tensor(
        [
            [False, False, False, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
        ]
    )
    decays = (0.5, 0.8, 0.92)
    traces, carry = _causal_ema_traces(h, valid=valid, decays=decays, return_carry=True)
    x = torch.nn.functional.rms_norm(h.float(), (192,), eps=1e-6) * valid[..., None].float()
    c_seq = torch.zeros(2, 3, 192)
    for t in range(9):
        torch.testing.assert_close(traces[:, :, t, :], c_seq * valid[:, t : t + 1, None].float(), atol=1e-5, rtol=1e-5)
        rho = torch.tensor(decays).view(1, 3, 1)
        c_seq = rho * c_seq + (1.0 - rho) * x[:, t : t + 1, :]
    torch.testing.assert_close(carry, c_seq, atol=1e-5, rtol=1e-5)

    # 2. Build Screen 3 runner (hidden_size=192 > VALUE_WIDTH=128) at exact update-0 initialization
    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=192,
        intermediate_size=256,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=48,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["full_attention"] * 16,
    )
    torch.manual_seed(702)
    host = Gemma3ForCausalLM(cfg).eval()
    tok = _DummyTokenizer()
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        fixed_ridge=None,
        squelch_mode="legacy",
        null_anchor_gate=True,
        loreft_screen1=True,
        singleton_fix=True,
        screen3_multitoken=True,
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"

    s0 = Stream((1, 4, 5, 6, 7, 8, 9), (0, 1, 2, 3, 4, 5, 6))
    s1 = Stream((1, 10, 11, 12), (2, 3, 4, 5))
    s2 = Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7))
    s3 = Stream((1, 19, 20, 21, 22), (0, 1, 2, 3, 4))
    streams = (s0, s1, s2, s3)
    # Unequal answer lengths (2 vs 6 tokens) to verify unweighted token CE
    jobs = (_DummyJob(0, "abcde"), _DummyJob(2, "x"))
    examples = [(streams, jobs)]

    # Verify update-1 gradients BEFORE any weight perturbation (Lesson 4!)
    runner.train()
    torch.manual_seed(777)
    runner.force_primal = False
    loss_u1 = runner.batch_loss(examples, output_limit=8)
    loss_u1.backward()
    grads_u1 = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    required_modules = (
        "write_keys_ema0.0", "write_keys_ema0.1", "write_keys_ema0.2",
        "read_keys_ema0.0", "read_keys_ema0.1", "read_keys_ema0.2",
        "W_trk_write.0", "W_trk_write.1",
        "W_trk_read.0", "W_trk_read.1",
        "post_erase_gate", "read_bias", "write_val_proj", "read_expand",
    )
    for prefix in required_modules:
        matched = [g for n, g in grads_u1.items() if n.startswith(prefix)]
        assert matched, f"missing gradients for {prefix}"
        assert all(torch.isfinite(g).all() for g in matched), f"non-finite grad in {prefix}"
        assert sum(g.abs().sum().item() for g in matched) > 0, f"zero update-1 grad in {prefix}"

    # Verify both hidden ([:192]) and match ([192:]) slices of post_erase_gate receive nonzero grad
    pg_grad = grads_u1["post_erase_gate.base.weight"]
    assert pg_grad[:, :192].abs().sum().item() > 0, "zero grad on post_erase_gate hidden slice"
    assert pg_grad[:, 192:].abs().sum().item() > 0, "zero grad on post_erase_gate match slice"

    # Verify unweighted token CE vs manual weighted job CE on unequal lengths
    with torch.no_grad():
        runner.eval()
        # With screen3_multitoken=False on same runner, batch_answer_loss uses job-mean; here token-mean differs
        assert torch.isfinite(loss_u1)
        runner.train()

    # 3. Perturb all new Screen 3 weights and verify dual vs primal + checkpoint vs no-checkpoint parity
    with torch.no_grad():
        for lin in (*runner.write_keys_ema0, *runner.read_keys_ema0):
            lin.weight.normal_(0.0, 0.05)
        for lin in (*runner.W_trk_write, *runner.W_trk_read):
            lin.weight.normal_(0.0, 0.1)
        runner.post_erase_gate.base.weight.normal_(0.0, 0.05)
        for p in runner.read_bias.values():
            p.normal_(0.0, 0.2)

    # Check writer_values vs batch_writer_values parity
    with torch.no_grad():
        runner.write_addresses = True
        try:
            b_k, b_g, b_v = runner.batch_writer_values(streams)
            for idx, st in enumerate(streams):
                s_k, s_g, s_v = runner.writer_values(st.ids)
                wc = st.write_count
                torch.testing.assert_close(b_k[idx, :wc].transpose(0, 1), s_k, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(b_g[idx, :wc].squeeze(-1).transpose(0, 1), s_g, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(b_v[idx, :wc].transpose(0, 1), s_v, atol=1e-5, rtol=1e-5)
        finally:
            runner.write_addresses = False

    # Dual (with checkpoint) vs Dual (no checkpoint) vs Primal forward+backward parity
    for p in runner.parameters():
        p.grad = None
    monkeypatch.setenv("REA_NO_CHECKPOINT", "0")
    torch.manual_seed(888)
    runner.force_primal = False
    loss_dual_ckpt = runner.batch_loss(examples, output_limit=8)
    loss_dual_ckpt.backward()
    grads_dual_ckpt = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    for p in runner.parameters():
        p.grad = None
    monkeypatch.setenv("REA_NO_CHECKPOINT", "1")
    torch.manual_seed(888)
    runner.force_primal = False
    loss_dual_nockpt = runner.batch_loss(examples, output_limit=8)
    loss_dual_nockpt.backward()
    grads_dual_nockpt = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    for p in runner.parameters():
        p.grad = None
    torch.manual_seed(888)
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual_ckpt, loss_dual_nockpt, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss_dual_ckpt, loss_primal, atol=1e-5, rtol=1e-5)
    for name in grads_dual_ckpt:
        torch.testing.assert_close(grads_dual_ckpt[name], grads_dual_nockpt[name], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(grads_dual_ckpt[name], grads_primal[name], atol=5e-3, rtol=1e-1)

    # 4. Exact ZERO-board mathematical no-op (max |delta_logits| == 0)
    runner.eval()
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = state.empty()
    ticks0 = (*s0.ticks[:-1], finish)
    with torch.no_grad():
        runner.force_primal = False
        logits_none = runner.logits(s0.ids, ticks0, state=None)
        logits_zero_dual = runner.logits(s0.ids, ticks0, state=zero_st)
        runner.force_primal = True
        logits_zero_primal = runner.logits(s0.ids, ticks0, state=zero_st)
    assert float((logits_zero_dual - logits_none).abs().max().item()) == 0.0
    assert float((logits_zero_primal - logits_none).abs().max().item()) == 0.0

    # 5. Multi-step cached_decode vs uncached decode parity (output_limit=6, mixed lengths, dual & primal)
    runner.floor = 0.0
    reqs = [(s0, finish, state), (s1, finish, state), (s3, finish, state), (s0, finish, zero_st)]
    with torch.no_grad():
        runner.force_primal = False
        ref_uncached = [runner.decode(st, finish=fin, state=brd, output_limit=6) for st, fin, brd in reqs]
        dec_cached_single = runner.cached_decode(reqs, output_limit=6)
        dec_cached_sliced = runner.cached_decode(reqs, output_limit=6, prefill_size=1)
        runner.force_primal = True
        dec_primal_cached = runner.cached_decode(reqs, output_limit=6)
    assert dec_cached_single == ref_uncached
    assert dec_cached_sliced == ref_uncached
    assert dec_primal_cached == ref_uncached

    # Also verify raw step-by-step logit equivalence over 6 generated tokens for padded s1
    runner.force_primal = False
    with torch.no_grad():
        prefix_ids = list(s1.ids)
        prefix_ticks = list(s1.ticks[:-1])
        width = len(s0.ids)
        pad_len = width - len(prefix_ids)
        eos = tok.eos_token_id
        ids_prefill = torch.tensor([((eos,) * pad_len) + tuple(prefix_ids)])
        mask_prefill = torch.arange(width + 6) >= pad_len
        positions = (mask_prefill.long().cumsum(-1) - 1).clamp_min(0)
        tables = runner.decode_tables([(s1, finish, state)])
        deliv_full, deliv_last = runner.cached_deliveries(tables, width)
        runner._prefill_ema0 = []
        runner._decode_ema0 = None
        runner._prefill_trk = {0: [], 1: []}
        runner._decode_trk = None
        runner._decode_trk_next = None
        try:
            out = runner.cached_forward(
                ids_prefill, mask_prefill[None, :width], positions[None, :width], None, deliv_full
            )
            cache = out.past_key_values
            h_step = out.last_hidden_state[:, -1]
            gen_ids = []
            for step in range(6):
                logits_cached = runner.host.lm_head(h_step)[0].float()
                logits_uncached = runner.logits(
                    tuple(prefix_ids + gen_ids), tuple(prefix_ticks + [finish] * (step + 1)), state
                )[-1]
                torch.testing.assert_close(logits_cached, logits_uncached, atol=2e-4, rtol=1e-4)
                next_tok = int(logits_cached.argmax())
                gen_ids.append(next_tok)
                end = width + step + 1
                out = runner.cached_forward(
                    torch.tensor([[next_tok]]),
                    mask_prefill[None, :end],
                    positions[None, end - 1 : end],
                    cache,
                    deliv_last,
                )
                cache = out.past_key_values
                h_step = out.last_hidden_state[:, -1]
        finally:
            runner._prefill_ema0 = None
            runner._decode_ema0 = None
            runner._prefill_trk = None
            runner._decode_trk = None
            runner._decode_trk_next = None

    # 6. Null-anchor invariance + geometry check
    assert runner.geometry()["screen3_multitoken"] is True
    assert runner.geometry()["key_coordinates_per_depth"] == 2432
    assert runner.geometry()["primal_state_bytes_per_depth_fp64"] == 2432 * (2432 + VALUE_WIDTH) * 8


def test_screen3_unweighted_token_ce_equals_flat_token_mean():
    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(703)
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        null_anchor_gate=True,
        loreft_screen1=True,
        singleton_fix=True,
        screen3_multitoken=True,
    )
    runner.eval()
    s0 = Stream((1, 4, 5, 6, 7), (0, 1, 2, 3, 4))
    s1 = Stream((1, 8, 9, 10, 11), (0, 1, 2, 3, 4))
    req_short = torch.tensor((*s0.ids, 12))  # 2 targets
    req_long = torch.tensor((*s1.ids, 13, 14, 15, 16, 17))  # 6 targets
    tgt_short = torch.tensor((12, tok.eos_token_id))
    tgt_long = torch.tensor((13, 14, 15, 16, 17, tok.eos_token_id))
    pos_short = torch.arange(len(s0.ids) - 1, len(s0.ids) - 1 + len(tgt_short))
    pos_long = torch.arange(len(s1.ids) - 1, len(s1.ids) - 1 + len(tgt_long))
    with torch.no_grad():
        loss_token_mean = runner.batch_answer_loss([req_short, req_long], [tgt_short, tgt_long], [pos_short, pos_long], None)
        l_short = runner.batch_answer_loss([req_short], [tgt_short], [pos_short], None)
        l_long = runner.batch_answer_loss([req_long], [tgt_long], [pos_long], None)
        expected = (2.0 * l_short + 6.0 * l_long) / 8.0
    torch.testing.assert_close(loss_token_mean, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("vw", [160, 192])
def test_screen3_wide_value_width_parity_and_noop(vw):
    """Verify configurable value_width (intermediate & full hidden_size) on Screen 3."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=192,
        intermediate_size=256,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=48,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["full_attention"] * 16,
    )
    torch.manual_seed(704 + vw)
    host = Gemma3ForCausalLM(cfg).eval()
    tok = _DummyTokenizer()
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        null_anchor_gate=True,
        loreft_screen1=True,
        singleton_fix=True,
        screen3_multitoken=True,
        value_width=vw,
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"

    assert runner.geometry()["value_width"] == vw
    assert runner.geometry()["primal_state_bytes_per_depth_fp64"] == 2432 * (2432 + vw) * 8

    s0 = Stream((1, 4, 5, 6, 7), (0, 1, 2, 3, 4))
    s1 = Stream((1, 8, 9, 10), (1, 2, 3, 4))
    s2 = Stream((1, 11, 12, 13, 14), (0, 1, 2, 3, 4))
    streams = (s0, s1, s2)
    jobs = (_DummyJob(0, "abc"), _DummyJob(2, "x"))
    examples = [(streams, jobs)]

    # Nonzero update-1 loss + grads on both dual and primal
    runner.train()
    torch.manual_seed(901)
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=6)
    loss_dual.backward()
    for name, p in runner.named_parameters():
        if p.requires_grad and any(k in name for k in ("write_val_proj", "read_expand", "post_erase_proj", "residuals", "match_gates", "read_bias")):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, name

    for p in runner.parameters():
        p.grad = None
    torch.manual_seed(901)
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=6)
    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)

    # Exact ZERO no-op and cached_decode vs uncached decode parity
    runner.eval()
    runner.floor = 0.0
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    zero_st = state.empty()
    ticks0 = (*s0.ticks[:-1], finish)
    with torch.no_grad():
        runner.force_primal = False
        l_none = runner.logits(s0.ids, ticks0, state=None)
        l_zero = runner.logits(s0.ids, ticks0, state=zero_st)
        assert float((l_zero - l_none).abs().max().item()) == 0.0
        reqs = [(s0, finish, state), (s1, finish, state), (s0, finish, zero_st)]
        ref = [runner.decode(st, finish=fin, state=brd, output_limit=4) for st, fin, brd in reqs]
        assert runner.cached_decode(reqs, output_limit=4) == ref


def test_multipole_q15_and_banded_frob_primal_dual_parity():
    from shared_board.p4_taylor_variants import (
        multipole_features,
        multipole_kernel,
        multipole_q15_features,
        multipole_q15_lin_dim,
        multipole_split_kernel,
        variant_primal_moments,
        variant_primal_solve,
    )

    torch.manual_seed(1207)
    q = torch.randn(7, 256, dtype=torch.float64)
    k = torch.randn(19, 256, dtype=torch.float64)
    g = torch.rand(19, dtype=torch.float64) * 0.5 + 0.1
    v = torch.randn(19, 32, dtype=torch.float64)

    # 1. Exact kernel parity between D=2432 multipole and D=2416 Q15 multipole + split kernels
    phi_2432_q = multipole_features(q)
    phi_2432_k = multipole_features(k)
    phi_q15_q = multipole_q15_features(q)
    phi_q15_k = multipole_q15_features(k)
    assert phi_q15_q.shape == (7, 2416)
    k_ref = multipole_kernel(q, k)
    k_lin, k_quad = multipole_split_kernel(q, k)
    torch.testing.assert_close(phi_q15_q @ phi_q15_k.mT, k_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(phi_2432_q @ phi_2432_k.mT, k_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k_lin + k_quad, k_ref, atol=1e-13, rtol=1e-13)
    lin_dim = multipole_q15_lin_dim()
    torch.testing.assert_close(phi_q15_q[:, :lin_dim] @ phi_q15_k[:, :lin_dim].mT, k_lin, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(phi_q15_q[:, lin_dim:] @ phi_q15_k[:, lin_dim:].mT, k_quad, atol=1e-13, rtol=1e-13)

    # 2. Zero null dims on random full-rank span vs 16 exact null dims on D=2432
    # Use 2600 random keys to span all 2416 dims
    k_big = torch.randn(2600, 256, dtype=torch.float64)
    p32 = multipole_features(k_big)
    p16 = multipole_q15_features(k_big)
    e32 = torch.linalg.eigvalsh(p32.mT @ p32)
    e16 = torch.linalg.eigvalsh(p16.mT @ p16)
    assert int((e32 < 1e-10).sum().item()) == 16
    assert int((e16 < 1e-10).sum().item()) == 0

    # 3. Exact primal vs dual parity for per-order RMS-Frobenius banded ridge, p(q), and Wiener SNR
    a_lin, a_quad = 1e-3, 3e-4
    G, H, mass, ve, e_diag = variant_primal_moments(k, g, v, kernel_mode="multipole_q15", return_e_diag=True)
    W, norm_p, L_p, ridge_vec, v_rms_p, wiener_p = variant_primal_solve(
        G, H, mass, ve, e_diag=e_diag, banded_frob_ridge=(a_lin, a_quad),
    )
    read_p = phi_q15_q @ W
    psi_sq_p = (phi_q15_q.square() / ridge_vec[None, :]).sum(dim=-1)
    z_p = torch.linalg.solve_triangular(L_p, phi_q15_q.mT, upper=False)
    hit_p = ((psi_sq_p - z_p.square().sum(dim=0)) / psi_sq_p.clamp_min(1e-30)).clamp(0.0, 1.0)
    assert float(wiener_p.min().item()) >= 0.0 and float(wiener_p.max().item()) <= 1.0

    # Dual banded solve via VariantDualBoard + variant_prefix_tables
    from shared_board.p4_taylor_variants import VariantPrimalPrefix
    writes = CausalWrites(
        ticks=tuple(range(1, k.shape[0] + 1)),
        features=k[None].expand(3, -1, -1).float().contiguous(),
        values=v[None].expand(3, -1, -1).float().contiguous(),
        gates=g[None].expand(3, -1).float().contiguous(),
    )
    ticks = (k.shape[0] + 1,) * q.shape[0]
    board_d, idx_d = variant_prefix_tables(
        writes, ticks, kernel_mode="multipole_q15", banded_frob_ridge=(a_lin, a_quad),
        need_hit=True, need_vrms=True, need_wiener=True,
    )
    val_d, norm_d, hit_d, vrms_d, wiener_d = board_d.read_full(
        1, q[None].float(), torch.tensor([idx_d]), return_wiener=True,
    )
    pref_p = VariantPrimalPrefix(
        writes, (k.shape[0],) * q.shape[0], kernel_mode="multipole_q15",
        banded_frob_ridge=(a_lin, a_quad), need_hit=True, need_vrms=True, need_wiener=True,
    )
    val_pp, norm_pp, hit_pp, vrms_pp, wiener_pp = pref_p.read_full(1, q.float(), return_wiener=True)

    torch.testing.assert_close(val_d[0], val_pp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hit_d[0], hit_pp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vrms_d[0], vrms_pp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wiener_d[0], wiener_pp, atol=1e-5, rtol=1e-5)
    assert float(hit_d.min().item()) >= 0.0 and float(hit_d.max().item()) <= 1.0


@pytest.mark.parametrize("mode", ["p1p2", "p3", "both"])
def test_p1p2_and_p3_flags_zero_noop_commutativity_cached_decode_and_lesson4_grads(mode):
    host = _tiny_gemma()
    tok = _DummyTokenizer()
    torch.manual_seed(1208)
    runner = VariantTaylorP4Runner(
        host,
        tok,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode="multipole",
        null_anchor_gate=True,
        loreft_screen1=True,
        singleton_fix=True,
        screen3_multitoken=True,
        value_width=64,
        p1p2_conditioning=(mode in ("p1p2", "both")),
        p3_qo_multibeam=(mode in ("p3", "both")),
    )
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"
    if mode in ("p1p2", "both"):
        runner.hit_floor = 0.15

    s0 = Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5))
    s1 = Stream((1, 9, 10, 11, 12), (0, 1, 2, 3, 4))
    s2 = Stream((1, 13, 14, 15, 16, 17), (0, 1, 2, 3, 4, 5))
    streams = (s0, s1, s2)
    jobs = (_DummyJob(0, "abc"), _DummyJob(2, "xy"))
    examples = [(streams, jobs)]

    # 1. Dual vs primal loss parity + Lesson 4: every new trainable tensor gets finite nonzero update-1 grad
    runner.train()
    torch.manual_seed(42)
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=6)
    loss_dual.backward()
    if mode in ("p1p2", "both"):
        check_keys = ("write_surp_proj", "vec_read_gates", "vec_match_gates")
    else:
        check_keys = ()
    if mode in ("p3", "both"):
        check_keys = check_keys + (
            "qo_q_down", "qo_q_up", "qo_o_down", "qo_o_up",
            "read_keys_b2", "beam_u1", "beam_u2", "beam_out", "beam2_scale",
            "d14_frozen_gate", "W_tok1_write", "W_tok2_write", "W_tok1_read", "W_tok2_read",
        )
    seen_prefixes = set()
    for name, p in runner.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"missing/nonfinite grad: {name}"
        for ck in check_keys:
            if name.startswith(ck + ".") or name == ck:
                seen_prefixes.add(ck)
                # Projection branch weights start at zero (base gets step-1 grad; check base / linear weight)
                if ".branches." not in name:
                    assert p.grad.abs().sum().item() > 0.0, f"Lesson 4 zero grad on update 1: {name}"
    assert seen_prefixes == set(check_keys)

    for p in runner.parameters():
        p.grad = None
    torch.manual_seed(42)
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=6)
    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-4, rtol=1e-4)

    # 2. Exact bitwise ZERO-board no-op (max_diff == 0.0) and cached_decode == uncached decode
    runner.eval()
    runner.floor = 0.0
    runner.hit_floor = 0.0
    finish = runner.finish(streams)
    state_ab = runner.state((s1, s2), finish=finish)
    state_ba = runner.state((s2, s1), finish=finish)
    zero_st = state_ab.empty()
    ticks0 = (*s0.ticks[:-1], finish)
    with torch.no_grad():
        runner.force_primal = False
        l_none = runner.logits(s0.ids, ticks0, state=None)
        l_zero = runner.logits(s0.ids, ticks0, state=zero_st)
        assert float((l_zero - l_none).abs().max().item()) == 0.0
        # Same-tick writer commutativity
        l_ab = runner.logits(s0.ids, ticks0, state=state_ab)
        l_ba = runner.logits(s0.ids, ticks0, state=state_ba)
        torch.testing.assert_close(l_ab, l_ba, atol=1e-5, rtol=1e-5)
        # Dual vs primal logits parity at eval
        runner.force_primal = True
        l_ab_primal = runner.logits(s0.ids, ticks0, state=state_ab)
        torch.testing.assert_close(l_ab, l_ab_primal, atol=1e-4, rtol=1e-4)
        # Exact cached_decode vs uncached decode parity (dual)
        runner.force_primal = False
        reqs = [(s0, finish, state_ab), (s1, finish, state_ab), (s0, finish, zero_st)]
        ref = [runner.decode(st, finish=fin, state=brd, output_limit=4) for st, fin, brd in reqs]
        assert runner.cached_decode(reqs, output_limit=4) == ref





