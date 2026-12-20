"""CPU-only demonstration of TokenSlotBank (v8.2 / v8.3 causal streaming slot board).

Runs in seconds with zero model downloads and illustrates the core properties of
the discrete slot board that scales past the 2,416-direction ridge ceiling:
  1. Constant 10.52 MiB BF16 board footprint (M=2,048 slots x 3 depths, d_val=640).
  2. Causal windowed Fermi-Dirac surprisal-budget waterfilling (zero cross-token write attention).
  3. Non-destructive priority-evict-or-skip overflow when a board fills past M slots.
  4. Exact empty-board identity (0.0 max logit difference vs. untouched host).
  5. Exact single-pass == KV-cached parity for the gated causal tag-reset reader.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from shared_board import TokenSlotBank, fermi_dirac_waterfill


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor, **_kwargs):
        return (hidden_states + 0.05 * torch.tanh(self.proj(hidden_states)),)


class _TinyInner(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 64, n_layers: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyLayer(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)[0]
        h = self.norm(h)
        return type("Out", (), {"last_hidden_state": h, "past_key_values": past_key_values or ()})()


class _TinyHost(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 64, n_layers: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "pad_token_id": 0})()
        self.model = _TinyInner(vocab=vocab, d_model=d_model, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache: bool = False):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=use_cache)
        return type("Out", (), {"logits": self.lm_head(out.last_hidden_state), "past_key_values": out.past_key_values})()


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")

    # 1. Exact production v8.2 / v8.3 board size and trainable parameter count
    prod_bank = TokenSlotBank(
        d_model=640,
        n_heads=4,
        d_head=64,
        d_val=640,
        num_bank_slots=2048,
        depths=(0, 7, 14),
        water_level=8.2,
        enable_compaction=True,
        board_dtype="bf16",
        use_bidir_ctx=False,
        waterfill_window=128,
        overflow_mode="priority_evict",
        use_tag_reset=True,
        value_mode="id_lowrank",
        val_rank=64,
        r0_hop1=False,
        r0_freeze_read=True,
        r0_init_res_gate=0.0,
    )
    board_mib = prod_bank.empty_state(device).nbytes() / (1024 * 1024)
    n_params = sum(p.numel() for p in prod_bank.parameters() if p.requires_grad)
    print("1. Production TokenSlotBank v8.2 / v8.3 footprint (Gemma 3 270M width=640):")
    print(f"   Fixed O(1) BF16 board = {board_mib:.2f} MiB (M=2,048 slots x 3 depths, d_val=640)")
    print(f"   Trainable parameters  = {n_params:,}")

    # 2. Causal windowed Fermi-Dirac surprisal-budget waterfilling
    s = torch.tensor([[1.2, 0.9, 10.5, 9.8, 1.4, 11.2, 0.8, 10.1]])
    z = torch.tensor([[-0.5, -0.4, 2.5, 2.1, -0.3, 3.0, -0.6, 2.2]])
    valid = torch.ones_like(s, dtype=torch.bool)
    target_mass = torch.sigmoid(s - 8.2).sum(dim=-1)
    gates = fermi_dirac_waterfill(z, target_mass, valid)
    print("\n2. Fermi-Dirac surprisal-budget gate (conserving total surprise mass):")
    print(f"   Low-surprisal filler gates : {[round(float(gates[0, i]), 3) for i in (0, 1, 4, 6)]}")
    print(f"   High-surprisal fact gates  : {[round(float(gates[0, i]), 3) for i in (2, 3, 5, 7)]}")

    # 3. Tiny mock host: empty-board parity + priority eviction + KV-cache tag-reset parity
    host = _TinyHost(vocab=256, d_model=64, n_layers=16).eval()
    bank = TokenSlotBank(
        d_model=64,
        n_heads=4,
        d_head=16,
        d_val=64,
        num_bank_slots=16,
        depths=(0, 7, 14),
        water_level=4.0,
        enable_compaction=True,
        board_dtype="bf16",
        use_bidir_ctx=False,
        waterfill_window=128,
        overflow_mode="priority_evict",
        use_tag_reset=True,
        value_mode="id_lowrank",
        val_rank=8,
        r0_hop1=False,
        r0_freeze_read=True,
        r0_init_res_gate=0.0,
    ).eval()

    empty = bank.empty_state(device)
    inp = torch.randint(1, 200, (1, 14))
    with torch.no_grad():
        base_logits = host(input_ids=inp).logits
        with bank.attach_reader_hooks(host, [empty]):
            empty_logits = host(input_ids=inp).logits
    print("\n3. Exact empty-board identity:")
    print(f"   max |bare_host - empty_board| = {(base_logits - empty_logits).abs().max().item():.2e}")

    # Write 4 peer passages into the 16-slot board (exercising priority eviction)
    peers = [torch.randint(1, 200, (24,)).tolist() for _ in range(4)]
    with torch.no_grad():
        cap = bank.capture_passage_tokens(host, peers)
        st, _, _, _, stats = bank.apply_wave(empty, cap)
        diag = bank.diagnostics(st)["depths"]
    print("\n4. Non-destructive priority eviction on a 16-slot board (4 peers x 24 tokens):")
    print(f"   Occupied slots per depth = {[d['n_occupied'] for d in diag]} / 16 | overflow_frac = {stats['overflow_frac']:.3f}")

    # Single-pass vs incremental KV-cached decode parity (with tag_reset_gate enabled)
    q = torch.randint(1, 200, (1, 10))
    with torch.no_grad():
        with bank.attach_reader_hooks(host, [st]):
            full_logits = host(input_ids=q).logits
        with bank.attach_reader_hooks(host, [st]):
            prefill_logits = host(input_ids=q[:, :6], use_cache=True).logits
            step_logits = [prefill_logits]
            for pos in range(6, 10):
                step_logits.append(host(input_ids=q[:, pos : pos + 1], use_cache=True).logits)
            inc_logits = torch.cat(step_logits, dim=1)
    print("\n5. Single-pass vs incremental KV-cached parity (causal tag-reset recurrence):")
    print(f"   max |single_pass - incremental| = {(full_logits - inc_logits).abs().max().item():.2e}")


if __name__ == "__main__":
    main()
