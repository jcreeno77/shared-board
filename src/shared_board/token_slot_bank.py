#!/usr/bin/env python3
"""Token-Level Discrete Slot Bank (`TokenSlotBank`) on Frozen Gemma-3-270M.

Unifies M3's proven token-level (context_t -> next_token_{t+1}) write/read
mechanism with an O(1) fixed-size discrete slot bank and 4-head softmax
cross-attention (v8 causal streaming architecture):
  - 3 board depths (configurable, default (0, 7, 14)) + 4 read landings
    ("0", "7", "14", "post").
  - Constant O(1) board: M=2048 slots x 3 depths x (K:256 BF16 + V:640 BF16 + occ:1 FP32)
    = 10.52 MiB (< 12.02 MiB budget) with lossless full-width d_val=640 token values.
  - 100% causal streaming writes: zero write-side all-token attention (`use_bidir_ctx=False`)
    and windowed Fermi-Dirac water-filling (`waterfill_window=128`) conserving surprise mass
    strictly inside each local window.
  - Non-destructive priority-evict-or-skip overflow (`overflow_mode="priority_evict"`):
    when full, higher-priority novel groups cleanly replace lowest-occupancy slots and
    lower-priority groups skip without averaging unrelated facts.
  - Gated causal tag-reset recurrence on Hop 1 (`use_tag_reset=True`) for cross-chunk
    tag switching across depths and KV-cached decode steps with exact single-pass parity.
  - Exact empty-board bare-Gemma parity (0.0 max logit diff) and exact
    train/eval leave-self-out equivalence.
"""

from __future__ import annotations

import hashlib
import math
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared_board.p4_realistic_runner import DEPTHS, LANDINGS, Projection

SEED: int = 20261217


def sparsemax_last_dim(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex along the last dimension."""
    z = logits.float()
    if mask is not None:
        z = z.masked_fill(~mask, -1e9)
    z_sorted, _ = torch.sort(z, dim=-1, descending=True)
    cumsum = torch.cumsum(z_sorted, dim=-1)
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    k = k.view((1,) * (z.ndim - 1) + (-1,))
    support = (1.0 + k * z_sorted) > cumsum
    if mask is not None:
        n_valid = mask.sum(dim=-1, keepdim=True).clamp_min(1)
        support = support & (k <= n_valid)
    k_z = support.sum(dim=-1, keepdim=True).clamp_min(1)
    tau = (cumsum.gather(-1, k_z - 1) - 1.0) / k_z.to(z.dtype)
    out = (z - tau).clamp_min(0.0)
    if mask is not None:
        out = out * mask.to(out.dtype)
    denom = out.sum(dim=-1, keepdim=True)
    return torch.where(denom > 1e-8, out / denom.clamp_min(1e-8), out)


DEFAULT_DEPTHS: tuple[int, ...] = (0, 7, 14)
DEFAULT_LANDINGS: tuple[str, ...] = tuple(LANDINGS)   # ("0", "7", "14", "post")
LANDING_TO_DEPTH: dict[str, int] = {"0": 0, "7": 1, "14": 2, "post": 2}
ACTIVE_GATE_FLOOR: float = 0.02
COMPACTION_SIM_THRESHOLD: float = 0.92

BOARD_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def resolve_board_dtype(name: str) -> torch.dtype:
    key = str(name).lower().strip()
    if key not in BOARD_DTYPE_MAP:
        raise ValueError(f"Unsupported board_dtype={name!r}; expected one of {tuple(BOARD_DTYPE_MAP)}")
    return BOARD_DTYPE_MAP[key]


def _apply_whiten(
    x: torch.Tensor,
    whiten_U: torch.Tensor | None,
    whiten_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Apply unsupervised low-rank ZCA damping: x - ((x @ U) * scale) @ U^T (exact identity when uncalibrated)."""
    if whiten_U is None or whiten_scale is None or whiten_U.shape[-1] == 0:
        return x
    proj = torch.matmul(x, whiten_U)
    return x - torch.matmul(proj * whiten_scale, whiten_U.transpose(0, 1))


def _fit_lowrank_whiten(
    sum_x: torch.Tensor,
    sum_xx: torch.Tensor,
    total_toks: int,
    rank: int,
    *,
    whiten_eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit top-`rank` principal damping (U, scale) from FP64 streaming moments (zero noise amplification)."""
    d_model = int(sum_x.shape[0])
    r = min(max(int(rank), 0), d_model)
    if r == 0 or total_toks < 2:
        return (
            torch.zeros((d_model, r), dtype=torch.float32),
            torch.zeros((r,), dtype=torch.float32),
        )
    mu = sum_x / float(total_toks)
    cov = (sum_xx / float(total_toks)) - torch.outer(mu, mu)
    cov = 0.5 * (cov + cov.transpose(0, 1))
    eigvals, eigvecs = torch.linalg.eigh(cov)
    vals = eigvals.flip(0).clamp_min(0.0)
    vecs = eigvecs.flip(1)
    max_val = float(vals[0].item())
    if max_val <= 1e-12:
        return (
            torch.zeros((d_model, r), dtype=torch.float32),
            torch.zeros((r,), dtype=torch.float32),
        )
    eps_floor = max(float(whiten_eps), 1e-6) * max_val
    tail_val = float(vals[r].item()) if r < d_model else 0.0
    lambda_ref = max(tail_val, eps_floor)
    eps = max(float(whiten_eps), 1e-6) * lambda_ref
    top_vals = vals[:r]
    top_vecs = vecs[:, :r]
    ratio = ((lambda_ref + eps) / (top_vals + eps)).clamp(0.0, 1.0)
    scale = torch.where(top_vals > lambda_ref, 1.0 - torch.sqrt(ratio), torch.zeros_like(top_vals))
    return top_vecs.to(torch.float32), scale.to(torch.float32)


def _gated_causal_scan(
    u_step: torch.Tensor,
    reset_logits: torch.Tensor,
    u_prev_time: torch.Tensor | None,
    *,
    block_size: int = 256,
) -> torch.Tensor:
    """Exact causal recurrence u_t = sigmoid(-r_t) * u_{t-1} + u_step_t (exact single-pass == KV-cached parity)."""
    _, T, _ = u_step.shape
    r_clamped = reset_logits.clamp(-8.0, 8.0)
    if T == 1:
        if u_prev_time is None:
            return u_step
        keep = torch.sigmoid(-r_clamped)  # (B, 1, 1)
        return keep * u_prev_time + u_step

    if T > block_size:
        chunks = []
        cur = u_prev_time
        for s in range(0, T, block_size):
            e = min(s + block_size, T)
            out_c = _gated_causal_scan(u_step[:, s:e], r_clamped[:, s:e], cur, block_size=block_size)
            chunks.append(out_c)
            cur = out_c[:, -1:, :]
        return torch.cat(chunks, dim=1)

    log_keep = F.logsigmoid(-r_clamped).squeeze(-1)  # (B, T), strictly <= 0
    cs = torch.cumsum(log_keep, dim=1)               # (B, T), monotonically non-increasing
    diff = cs.unsqueeze(2) - cs.unsqueeze(1)         # (B, T, T), <= 0 on lower triangle
    tri_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=u_step.device), diagonal=1)
    weights = torch.exp(diff.masked_fill(tri_mask.unsqueeze(0), -1e9))
    u_local = torch.matmul(weights, u_step)
    if u_prev_time is not None:
        u_local = u_local + torch.exp(cs).unsqueeze(-1) * u_prev_time
    return u_local


def make_passage_tag(token_ids: list[int], d_head: int = 64) -> torch.Tensor:
    """Deterministic isotropic unit tag u_p in S^(d_head-1) hashed purely from a passage's token IDs."""
    payload = struct.pack(f"<{len(token_ids)}I", *(int(x) & 0xFFFFFFFF for x in token_ids))
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    seed = int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn((d_head,), generator=gen, dtype=torch.float32)
    return v / v.norm().clamp_min(1e-6)


class _FermiDiracWaterfillFn(torch.autograd.Function):
    """Exact mass-conserving Fermi-Dirac projection: g_t = sigmoid(z_t - nu) s.t. sum_t g_t = target_mass.

    Properties:
      - Exact shift invariance: z -> z + c shifts nu -> nu + c, leaving g_t bitwise unchanged.
      - Exact mass conservation even when z concentrates heavily on 1-2 tokens.
      - Smooth C^inf everywhere on valid positions (no dead-ReLU on low-surprisal topic words).
      - Exact implicit analytical backward: sum_i (dL/dz_i) == 0 on every row.
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor, target_mass: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # z: (B, L) fp32, target_mass: (B, 1) fp32, valid_mask: (B, L) bool
        v_f = valid_mask.to(z.dtype)
        n_valid = v_f.sum(dim=-1, keepdim=True)  # (B, 1)
        # Clamp strictly inside (0, n_valid - eps) when n_valid > 0 so sigmoid root is finite
        eps = 1e-5
        m_clamped = target_mass.clamp(min=0.0)
        zero_row = (m_clamped <= eps) | (n_valid <= 0.5)
        full_row = (~zero_row) & (m_clamped >= (n_valid - eps))
        m_safe = torch.minimum(m_clamped.clamp_min(eps), (n_valid - eps).clamp_min(eps))

        # Vectorized 28-step bisection for nu such that sum_{valid} sigmoid(z - nu) == m_safe
        z_valid_hi = z.masked_fill(~valid_mask, -1e9).max(dim=-1, keepdim=True).values
        z_valid_lo = z.masked_fill(~valid_mask, 1e9).min(dim=-1, keepdim=True).values
        lo = z_valid_lo - 16.0
        hi = z_valid_hi + 16.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            s = (torch.sigmoid(z - mid) * v_f).sum(dim=-1, keepdim=True)
            # s is strictly decreasing in nu: if s > m_safe, increase nu (lo = mid)
            too_high = s > m_safe
            lo = torch.where(too_high, mid, lo)
            hi = torch.where(too_high, hi, mid)
        nu = 0.5 * (lo + hi)
        g = torch.sigmoid(z - nu) * v_f
        g = torch.where(zero_row, torch.zeros_like(g), g)
        g = torch.where(full_row, v_f, g)
        ctx.save_for_backward(g, v_f, zero_row, full_row)
        return g

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor):
        g, v_f, zero_row, full_row = ctx.saved_tensors
        active_row = (~zero_row) & (~full_row)
        w = (g * (1.0 - g)) * v_f  # (B, L)
        w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        weighted_mean = (w * grad_g).sum(dim=-1, keepdim=True) / w_sum
        grad_z = w * (grad_g - weighted_mean)
        grad_z = torch.where(active_row, grad_z, torch.zeros_like(grad_z))
        return grad_z, None, None


def fermi_dirac_waterfill(z: torch.Tensor, target_mass: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return _FermiDiracWaterfillFn.apply(z.float(), target_mass.float(), valid_mask)


def _make_block_orthogonal_seeds(
    n_depths: int, num_slots: int, n_heads: int, d_head: int, seed: int
) -> torch.Tensor:
    """Deterministic unit-norm per-head orthogonal seeds: shape (n_depths, M, H, d_head)."""
    g = torch.Generator().manual_seed(seed + 131)
    out = torch.empty((n_depths, num_slots, n_heads, d_head), dtype=torch.float32)
    for d in range(n_depths):
        for h in range(n_heads):
            blocks = []
            rem = num_slots
            while rem > 0:
                q = torch.empty((d_head, d_head), dtype=torch.float32)
                nn.init.orthogonal_(q, generator=g)
                take = min(rem, d_head)
                blocks.append(q[:take])
                rem -= take
            out[d, :, h, :] = F.normalize(torch.cat(blocks, dim=0), dim=-1, eps=1e-6)
    return out


@dataclass
class TokenBankState:
    """Fixed O(1) 3-accumulator discrete slot bank state across 3 depths.

    For each depth d in (0, 1, 2):
      - num_K[d]: (M, H, d_head) FP32 occupancy-weighted key sum
      - num_V[d]: (M, d_val)     FP32 occupancy-weighted value sum
      - occ[d]:   (M,)           FP32 non-negative occupancy sum
    Optional diagnostic-only `slot_pairs` (not part of board bytes) tracks first
    written (tok_id, next_tok_id) per slot when measuring false_merge_frac.
    """

    num_K: list[torch.Tensor]
    num_V: list[torch.Tensor]
    occ: list[torch.Tensor]
    slot_pairs: list[torch.Tensor] | None = None

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.num_K, *self.num_V, *self.occ))

    def clone(self) -> "TokenBankState":
        return TokenBankState(
            num_K=[t.clone() for t in self.num_K],
            num_V=[t.clone() for t in self.num_V],
            occ=[t.clone() for t in self.occ],
            slot_pairs=[t.clone() for t in self.slot_pairs] if self.slot_pairs is not None else None,
        )

    def detach_clone(self) -> "TokenBankState":
        return TokenBankState(
            num_K=[t.detach().clone() for t in self.num_K],
            num_V=[t.detach().clone() for t in self.num_V],
            occ=[t.detach().clone() for t in self.occ],
            slot_pairs=[t.detach().clone() for t in self.slot_pairs] if self.slot_pairs is not None else None,
        )

    def add_deltas(
        self,
        dK: list[torch.Tensor],
        dV: list[torch.Tensor],
        dO: list[torch.Tensor],
        slot_pairs: list[torch.Tensor] | None = None,
        evict_masks: list[torch.Tensor | None] | None = None,
    ) -> "TokenBankState":
        new_K, new_V, new_O = [], [], []
        for i, (a_k, b_k, a_v, b_v, a_o, b_o) in enumerate(
            zip(self.num_K, dK, self.num_V, dV, self.occ, dO, strict=True)
        ):
            ev = evict_masks[i] if evict_masks is not None else None
            if ev is not None:
                keep_f = (~ev).to(torch.float32)
                base_k = a_k.float() * keep_f[:, None, None]
                base_v = a_v.float() * keep_f[:, None]
                base_o = a_o.float() * keep_f
            else:
                base_k = a_k.float()
                base_v = a_v.float()
                base_o = a_o.float()
            new_K.append((base_k + b_k.float()).to(a_k.dtype))
            new_V.append((base_v + b_v.float()).to(a_v.dtype))
            new_O.append((base_o + b_o.float()).clamp_min(0.0).to(a_o.dtype))
        return TokenBankState(
            num_K=new_K,
            num_V=new_V,
            occ=new_O,
            slot_pairs=slot_pairs if slot_pairs is not None else self.slot_pairs,
        )

    def subtract_agent(
        self,
        dK_a: list[torch.Tensor],
        dV_a: list[torch.Tensor],
        dO_a: list[torch.Tensor],
    ) -> "TokenBankState":
        """Exact leave-self-out via linear 3-accumulator subtraction (valid without requester-coupled merges)."""
        new_K, new_V, new_O = [], [], []
        for k, v, o, dk, dv, do in zip(self.num_K, self.num_V, self.occ, dK_a, dV_a, dO_a, strict=True):
            o_rem = (o.float() - do.float()).clamp_min(0.0)
            alive = (o_rem > 1e-7).to(torch.float32)
            new_O.append((o_rem * alive).to(o.dtype))
            new_K.append(((k.float() - dk.float()) * alive[:, None, None]).to(k.dtype))
            new_V.append(((v.float() - dv.float()) * alive[:, None]).to(v.dtype))
        return TokenBankState(num_K=new_K, num_V=new_V, occ=new_O)


class BidirectionalTokenContext(nn.Module):
    """Lightweight 1-layer zero-gated bidirectional self-attention over passage tokens.

    Allows tokens anywhere in a passage (e.g. a birthplace at line 1) to exchange
    context with tokens later in the passage (e.g. a buried topic at line 10).
    Initialized with zero output gate so step 0 preserves pure Gemma token states.
    """

    def __init__(self, d_model: int = 640, n_heads: int = 4, d_head: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        inner = n_heads * d_head
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=0.02)
        self.ctx_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, last_norm: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (ctx, ctx_delta) both of shape (B, T, d_model)."""
        B, T, _ = last_norm.shape
        q = self.q_proj(last_norm).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(last_norm).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(last_norm).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        logits = torch.matmul(q, k.transpose(-2, -1)) * math.sqrt(float(self.d_head))
        logits = logits.masked_fill(~valid_mask[:, None, None, :], -1e9)
        probs = F.softmax(logits, dim=-1) * valid_mask[:, None, :, None].to(logits.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, self.n_heads * self.d_head)
        delta = torch.tanh(self.ctx_gate) * self.o_proj(out)
        delta = delta * valid_mask.unsqueeze(-1).to(delta.dtype)
        return last_norm + delta, delta


def merge_post_bg_onto_live(
    st_live: TokenBankState,
    post_bg: TokenBankState,
    cum_evict: list[torch.Tensor | None],
) -> TokenBankState:
    """Attach detached post-wave background writes onto live autograd `st_live`, zeroing grad on evicted slots."""
    bg_after_K, bg_after_V, bg_after_O, ev_masks = [], [], [], []
    for i in range(len(st_live.occ)):
        ev_i = cum_evict[i]
        if ev_i is not None and bool(ev_i.any().item()):
            keep_f = (~ev_i).to(torch.float32)
            bg_after_K.append(post_bg.num_K[i].float() - st_live.num_K[i].detach().float() * keep_f[:, None, None])
            bg_after_V.append(post_bg.num_V[i].float() - st_live.num_V[i].detach().float() * keep_f[:, None])
            bg_after_O.append((post_bg.occ[i].float() - st_live.occ[i].detach().float() * keep_f).clamp_min(0.0))
            ev_masks.append(ev_i)
        else:
            bg_after_K.append(post_bg.num_K[i].float() - st_live.num_K[i].detach().float())
            bg_after_V.append(post_bg.num_V[i].float() - st_live.num_V[i].detach().float())
            bg_after_O.append((post_bg.occ[i].float() - st_live.occ[i].detach().float()).clamp_min(0.0))
            ev_masks.append(None)
    return st_live.add_deltas(bg_after_K, bg_after_V, bg_after_O, evict_masks=ev_masks)


class TokenDepthBank(nn.Module):
    """Per-depth token writer and fixed-size slot bank update module."""

    def __init__(
        self,
        d_model: int = 640,
        n_heads: int = 4,
        d_head: int = 64,
        d_val: int = 640,
        water_level: float = 6.5,
        waterfill_window: int = 128,
        overflow_mode: str = "priority_evict",
        val_res_kind: str = "linear",
        value_mode: str = "id_lowrank",
    ) -> None:
        super().__init__()
        if n_heads != 4:
            raise ValueError(f"TokenDepthBank requires n_heads=4 (2 syntax + 1 entity + 1 tag), got {n_heads}")
        if overflow_mode not in ("priority_evict", "sparsemax"):
            raise ValueError(f"Unsupported overflow_mode={overflow_mode!r}")
        if val_res_kind not in ("linear", "projection"):
            raise ValueError(f"Unsupported val_res_kind={val_res_kind!r}")
        if value_mode not in ("id_lowrank", "full"):
            raise ValueError(f"Unsupported value_mode={value_mode!r}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_key = n_heads * d_head
        self.d_val = d_val
        self.waterfill_window = int(waterfill_window)
        self.overflow_mode = overflow_mode
        self.val_res_kind = val_res_kind
        self.value_mode = value_mode

        # Heads 0..1: pre-answer local syntax/context key from h_d[t]
        self.write_key = Projection(d_model, 2 * d_head, bias=False)
        nn.init.orthogonal_(self.write_key.base.weight)
        # Head 2: self-indexed entity/topic key from h_d[t+1] (the surprising token itself)
        self.write_entity_key = Projection(d_model, d_head, bias=False)
        nn.init.orthogonal_(self.write_entity_key.base.weight)

        # Value residual: disabled in v8.1 `id_lowrank` so frozen lossless E[tok_{t+1}] stays uncorrupted
        if value_mode == "id_lowrank":
            self.val_residual: nn.Module | None = None
        elif val_res_kind == "projection":
            self.val_residual = Projection(d_model, d_val, bias=False, zero=True)
        else:
            self.val_residual = nn.Linear(d_model, d_val, bias=False)
            nn.init.zeros_(self.val_residual.weight)

        # Surprise-budget conserved gate (NO global bias; fixed water_level buffer prevents collapse)
        self.write_gate_ctx = nn.Linear(d_model, 1, bias=False)
        self.write_gate_h = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.write_gate_ctx.weight, std=1e-3)
        nn.init.normal_(self.write_gate_h.weight, std=1e-3)
        # Initial s_scale = 2.0 (via inverse softplus) gives sharp step-0 separation between
        # low-surprisal boilerplate (< 2.5 nats) and surprising entity/answer tokens (> 6.5 nats).
        self.log_s_scale = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32))
        self.register_buffer("water_level", torch.tensor(float(water_level), dtype=torch.float32))

        # Legacy sparsemax overflow routing controls (created only in sparsemax mode; zero dead params in v8)
        if overflow_mode == "sparsemax":
            self.log_tau_route: nn.Parameter | None = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
            self.log_beta: nn.Parameter | None = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
            self.overflow_skip_bias: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.log_tau_route = None
            self.log_beta = None
            self.overflow_skip_bias = None

    def project_tokens(
        self,
        h_d: torch.Tensor,                  # (B, L, d_model) pre-layer hidden state at token t
        h_next_d: torch.Tensor,             # (B, L, d_model) pre-layer hidden state at token t+1
        ctx: torch.Tensor,                  # (B, L, d_model) causal normalized final state at t+1
        passage_tags: torch.Tensor,         # (B, d_head)     deterministic unit tag u_p per passage
        v_frozen: torch.Tensor,             # (B, L, d_val)   projected frozen embedding of next token t+1
        surprisal: torch.Tensor,            # (B, L)          frozen-host NLL of ids[t+1] | ids[:t+1]
        valid_mask: torch.Tensor,           # (B, L) bool
        depth_mean: torch.Tensor | None = None,
        whiten_U: torch.Tensor | None = None,
        whiten_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute [2 syntax, 1 self-indexed entity, 1 passage-tag] keys, values, and windowed mass-conserved gates."""
        B, L, _ = h_d.shape
        h_f = h_d.float()
        h_next_f = h_next_d.float()
        if depth_mean is not None:
            dm = depth_mean.view(1, 1, -1)
            h_f = h_f - dm
            h_next_f = h_next_f - dm
        h_f = _apply_whiten(h_f, whiten_U, whiten_scale)
        h_next_f = _apply_whiten(h_next_f, whiten_U, whiten_scale)
        h_n = F.rms_norm(h_f, (self.d_model,), eps=1e-6)
        h_next_n = F.rms_norm(h_next_f, (self.d_model,), eps=1e-6)

        k_loc = F.normalize(self.write_key(h_n).view(B, L, 2, self.d_head), dim=-1, eps=1e-6)
        k_ent = F.normalize(self.write_entity_key(h_next_n).view(B, L, 1, self.d_head), dim=-1, eps=1e-6)
        k_tag = passage_tags.to(device=h_d.device, dtype=torch.float32).view(B, 1, 1, self.d_head).expand(B, L, 1, self.d_head)
        k_w = torch.cat((k_loc, k_ent, k_tag), dim=2)  # (B, L, 4, d_head)
        ctx_f = ctx.float()
        v_w = v_frozen if self.val_residual is None else (v_frozen + self.val_residual(ctx_f))

        s_f = surprisal.float()
        s_scale = F.softplus(self.log_s_scale)
        z = s_scale * s_f + (self.write_gate_ctx(ctx_f) + self.write_gate_h(h_n)).squeeze(-1)
        surp_contrib = torch.where(
            valid_mask & (s_f > 1e-6),
            torch.sigmoid(s_f - self.water_level),
            torch.zeros_like(s_f),
        )
        mass = surp_contrib.sum(dim=-1, keepdim=True)  # (B, 1) total passage surprise mass
        W = self.waterfill_window
        if W > 0 and L > W:
            n_win = (L + W - 1) // W
            L_pad = n_win * W
            pad = L_pad - L
            if pad > 0:
                z_w = F.pad(z, (0, pad), value=0.0)
                sc_w = F.pad(surp_contrib, (0, pad), value=0.0)
                vm_w = F.pad(valid_mask, (0, pad), value=False)
            else:
                z_w, sc_w, vm_w = z, surp_contrib, valid_mask
            z_w = z_w.view(B * n_win, W)
            sc_w = sc_w.view(B * n_win, W)
            vm_w = vm_w.view(B * n_win, W)
            g_w = fermi_dirac_waterfill(z_w, sc_w.sum(dim=-1, keepdim=True), vm_w).view(B, L_pad)[:, :L]
        else:
            g_w = fermi_dirac_waterfill(z, mass, valid_mask)
        return k_w, v_w, g_w, mass

    def effective_kv_occ(
        self,
        num_K: torch.Tensor,   # (M, H, d_head)
        num_V: torch.Tensor,   # (M, d_val)
        occ: torch.Tensor,     # (M,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice strictly to occupied slots in FP32; unit-normalize Heads 0..2, keep Head 3 unnormalized."""
        occ_f = occ.float()
        occ_idx = torch.nonzero(occ_f > 1e-6, as_tuple=False).squeeze(-1)
        if occ_idx.numel() == 0:
            return (
                occ_idx,
                torch.empty((0, self.n_heads, self.d_head), dtype=torch.float32, device=num_K.device),
                torch.empty((0, self.d_val), dtype=torch.float32, device=num_V.device),
                torch.empty((0,), dtype=torch.float32, device=occ.device),
            )
        occ_o = occ_f[occ_idx]
        K_avg = num_K[occ_idx].float() / occ_o.clamp_min(1e-6)[:, None, None]
        K_content = F.normalize(K_avg[:, :3, :], dim=-1, eps=1e-6)
        K_tag = K_avg[:, 3:4, :]  # unnormalized: norm=1 for 1 passage, ~1/sqrt(C) for C-passage merged boilerplate
        K_occ = torch.cat((K_content, K_tag), dim=1)
        V_occ = num_V[occ_idx].float() / occ_o.clamp_min(1e-6)[:, None]
        return occ_idx, K_occ, V_occ, occ_o

    def _route_priority_evict(
        self,
        *,
        M: int,
        occ_pre: torch.Tensor,
        free_idx: torch.Tensor,
        n_free: int,
        rem_b: torch.Tensor,
        rem_g: torch.Tensor,
        rem_gkv: torch.Tensor,
        group_t: torch.Tensor,
        n_novel_reps: int,
        d_occ: torch.Tensor,
        d_num_KV: torch.Tensor,
        roots_t: torch.Tensor | None = None,
        rem_p: torch.Tensor | None = None,
        slot_pairs_next: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int, int]:
        """Non-destructive priority-evict-or-skip overflow: top-priority groups take free slots,
        then compete 1-to-1 against lowest-occ eligible slots; winners cleanly replace, losers skip."""
        device = rem_g.device
        with torch.no_grad():
            stageA_touched = d_occ.detach().sum(dim=0) > 1e-6
            grp_g = torch.zeros((n_novel_reps,), dtype=torch.float32, device=device)
            grp_g.index_add_(0, group_t, rem_g.detach())
            prio_order = torch.argsort(grp_g, descending=True)

            slot_for_grp = torch.full((n_novel_reps,), -1, dtype=torch.long, device=device)
            n_take = min(n_free, n_novel_reps)
            if n_take > 0:
                slot_for_grp[prio_order[:n_take]] = free_idx[:n_take]

            ov_grps = prio_order[n_take:]
            n_ov_grps = int(ov_grps.numel())
            evict_mask: torch.Tensor | None = None
            n_evicted = 0
            if n_ov_grps > 0:
                occ_f = occ_pre.float()
                elig_mask = (occ_f > 1e-6) & (~stageA_touched)
                n_elig = int(elig_mask.sum().item())
                k_cand = min(n_ov_grps, n_elig)
                if k_cand > 0:
                    occ_cand = occ_f.masked_fill(~elig_mask, 1e9)
                    low_occ, low_slots = torch.topk(occ_cand, k=k_cand, largest=False, sorted=True)
                    cand_grps = ov_grps[:k_cand]
                    wins = grp_g[cand_grps] > low_occ
                    n_evicted = int(wins.sum().item())
                    if n_evicted > 0:
                        win_grps = cand_grps[wins]
                        win_slots = low_slots[wins]
                        slot_for_grp[win_grps] = win_slots
                        evict_mask = torch.zeros((M,), dtype=torch.bool, device=device)
                        evict_mask[win_slots] = True
            n_skipped = n_ov_grps - n_evicted
            tok_slots = slot_for_grp[group_t]
            keep_tok = tok_slots >= 0

        if keep_tok.any():
            w_b = rem_b[keep_tok]
            w_s = tok_slots[keep_tok]
            d_occ = d_occ.index_put((w_b, w_s), rem_g[keep_tok], accumulate=True)
            d_num_KV = d_num_KV.index_put((w_b, w_s), rem_gkv[keep_tok], accumulate=True)
        if rem_p is not None and slot_pairs_next is not None and roots_t is not None:
            assigned_grps = torch.nonzero(slot_for_grp >= 0, as_tuple=False).squeeze(-1)
            if assigned_grps.numel() > 0:
                slot_pairs_next[slot_for_grp[assigned_grps]] = rem_p[roots_t[assigned_grps]]
        return d_occ, d_num_KV, evict_mask, n_ov_grps, n_evicted, n_skipped

    @torch.no_grad()
    def precompute_wave_cache(
        self,
        num_K_base: torch.Tensor,           # (M, H, d_head)
        num_V_base: torch.Tensor,           # (M, d_val)
        occ_base: torch.Tensor,             # (M,)
        k_w: torch.Tensor,                  # (B, L, H, d_head)
        v_w: torch.Tensor,                  # (B, L, d_val)
        g_w: torch.Tensor,                  # (B, L) in [0, 1]
        *,
        enable_compaction: bool = True,
        compaction_threshold: float = COMPACTION_SIM_THRESHOLD,
        gate_floor: float = ACTIVE_GATE_FLOOR,
    ) -> dict[str, Any]:
        """Precompute reusable active tokens, Stage-A similarity vs base state, and Stage-B match matrix."""
        M = occ_base.shape[0]
        device = k_w.device
        active_mask = g_w > gate_floor
        act_b, act_t = torch.nonzero(active_mask, as_tuple=True)
        n_active = int(act_b.numel())
        if n_active == 0:
            return {"n_active": 0}

        k_act = k_w[act_b, act_t]
        v_act = v_w[act_b, act_t]
        g_act = g_w[act_b, act_t]
        H, D = k_act.shape[1], k_act.shape[2]
        kv_act = torch.cat((k_act.reshape(n_active, H * D), v_act), dim=-1)
        gkv_act = g_act[:, None] * kv_act
        k_act_c = k_act[:, :3].detach()
        vn_act = F.normalize(v_act.detach(), dim=-1, eps=1e-6)

        intra_match_full: torch.Tensor | None = None
        s_base_slot: torch.Tensor | None = None
        if enable_compaction:
            if n_active > 1:
                cos_k_intra = torch.matmul(k_act_c.permute(1, 0, 2), k_act_c.permute(1, 2, 0)).min(dim=0).values
                cos_v_intra = torch.matmul(vn_act, vn_act.transpose(0, 1))
                intra_match_full = torch.minimum(cos_k_intra, cos_v_intra) >= compaction_threshold
            s_base_slot = torch.full((n_active, M), -2.0, dtype=torch.float32, device=device)
            occ_idx_b, K_occ_b, V_occ_b, _ = self.effective_kv_occ(num_K_base, num_V_base, occ_base)
            if occ_idx_b.numel() > 0:
                cos_k_b = torch.matmul(k_act_c.permute(1, 0, 2), K_occ_b[:, :3].permute(1, 2, 0)).min(dim=0).values
                vn_occ_b = F.normalize(V_occ_b, dim=-1, eps=1e-6)
                cos_v_b = torch.matmul(vn_act, vn_occ_b.transpose(0, 1))
                s_base_slot[:, occ_idx_b] = torch.minimum(cos_k_b, cos_v_b)

        return {
            "n_active": n_active,
            "act_b": act_b,
            "act_t": act_t,
            "k_act": k_act,
            "v_act": v_act,
            "g_act": g_act,
            "kv_act": kv_act,
            "gkv_act": gkv_act,
            "k_act_c": k_act_c,
            "vn_act": vn_act,
            "intra_match_full": intra_match_full,
            "s_base_slot": s_base_slot,
            "base_occ": occ_base.float(),
            "base_K_sig": num_K_base[:, 0, 0].float(),
        }

    def precompute_live_loo_cache(
        self,
        num_K_pre: torch.Tensor,            # (M, H, d_head)
        num_V_pre: torch.Tensor,            # (M, d_val)
        occ_pre: torch.Tensor,              # (M,)
        k_w: torch.Tensor,                  # (B, L, H, d_head) with grad
        v_w: torch.Tensor,                  # (B, L, d_val) with grad
        g_w: torch.Tensor,                  # (B, L) with grad
        *,
        compaction_threshold: float = COMPACTION_SIM_THRESHOLD,
        gate_floor: float = ACTIVE_GATE_FLOOR,
    ) -> dict[str, Any]:
        """Precompute exact leave-one-out Stage-A/Stage-B compaction cache for B live agents vs fixed `occ_pre`."""
        B, L, H, D = k_w.shape
        device = k_w.device
        with torch.no_grad():
            free_idx = torch.nonzero(occ_pre <= 1e-6, as_tuple=False).squeeze(-1)
            n_free = int(free_idx.numel())
            active_mask = g_w > gate_floor
            act_b, act_t = torch.nonzero(active_mask, as_tuple=True)
            n_active = int(act_b.numel())
            mean_gate_per_b = g_w.detach().mean(dim=-1).cpu().tolist()
            act05_per_b = (g_w.detach() > 0.05).float().sum(dim=-1).cpu().tolist()

        if n_active == 0:
            return {
                "B": B, "H": H, "D": D, "n_active": 0, "free_idx": free_idx, "n_free": n_free,
                "mean_gate_per_b": mean_gate_per_b, "act05_per_b": act05_per_b,
            }

        # Keep autograd graph on active packed (kv, g*kv) computed ONCE across all B live passages!
        k_act = k_w[act_b, act_t]
        v_act = v_w[act_b, act_t]
        g_act = g_w[act_b, act_t]
        kv_act = torch.cat((k_act.reshape(n_active, H * D), v_act), dim=-1)
        gkv_act = g_act[:, None] * kv_act

        with torch.no_grad():
            occ_idx, K_occ, V_occ, _ = self.effective_kv_occ(num_K_pre, num_V_pre, occ_pre)
            if occ_idx.numel() > 0:
                cos_k_min = torch.matmul(
                    k_act[:, :3].detach().permute(1, 0, 2), K_occ[:, :3].detach().permute(1, 2, 0)
                ).min(dim=0).values
                vn_act = F.normalize(v_act.detach(), dim=-1, eps=1e-6)
                vn_occ = F.normalize(V_occ.detach(), dim=-1, eps=1e-6)
                s_joint = torch.minimum(cos_k_min, torch.matmul(vn_act, vn_occ.transpose(0, 1)))
                best_s, best_pos = s_joint.max(dim=-1)
                matched = best_s >= compaction_threshold
                m_idx = torch.nonzero(matched, as_tuple=False).squeeze(-1)
                rem_idx = torch.nonzero(~matched, as_tuple=False).squeeze(-1)
                m_slots = occ_idx[best_pos[m_idx]] if m_idx.numel() > 0 else occ_idx.new_empty((0,))
            else:
                vn_act = F.normalize(v_act.detach(), dim=-1, eps=1e-6)
                m_idx = act_b.new_empty((0,))
                m_slots = act_b.new_empty((0,))
                rem_idx = torch.arange(n_active, device=device, dtype=torch.long)

            n_rem_all = int(rem_idx.numel())
            if n_rem_all > 1:
                rem_k_c = k_act[rem_idx, :3].detach()
                cos_k_r = torch.matmul(rem_k_c.permute(1, 0, 2), rem_k_c.permute(1, 2, 0)).min(dim=0).values
                vn_r = vn_act[rem_idx]
                intra_match_rem = torch.minimum(cos_k_r, torch.matmul(vn_r, vn_r.transpose(0, 1))) >= compaction_threshold
            else:
                intra_match_rem = None

        return {
            "B": B, "H": H, "D": D, "n_active": n_active,
            "free_idx": free_idx, "n_free": n_free,
            "mean_gate_per_b": mean_gate_per_b, "act05_per_b": act05_per_b,
            "m_b": act_b[m_idx], "m_slots": m_slots,
            "m_g": g_act[m_idx], "m_gkv": gkv_act[m_idx],
            "r_b": act_b[rem_idx],
            "r_k": k_act[rem_idx], "r_kv": kv_act[rem_idx], "r_g": g_act[rem_idx],
            "r_gkv": gkv_act[rem_idx],
            "intra_match_rem": intra_match_rem,
        }

    def compute_live_loo_deltas(
        self,
        seed_K: torch.Tensor,
        num_K_pre: torch.Tensor,
        num_V_pre: torch.Tensor,
        occ_pre: torch.Tensor,
        loo_cache: dict[str, Any],
        exclude_b: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float], torch.Tensor | None]:
        """Apply exact leave-one-out peer compaction excluding `exclude_b` (KV-packed scatter & reduce)."""
        B_all = int(loo_cache["B"])
        B_peer = B_all - 1
        H, D = int(loo_cache["H"]), int(loo_cache["D"])
        d_k = H * D
        d_kv = d_k + self.d_val
        M = seed_K.shape[0]
        device = seed_K.device

        d_occ = torch.zeros((B_peer, M), dtype=torch.float32, device=device)
        d_num_KV = torch.zeros((B_peer, M, d_kv), dtype=torch.float32, device=device)
        evict_mask: torch.Tensor | None = None

        mg_list = loo_cache["mean_gate_per_b"]
        a05_list = loo_cache["act05_per_b"]
        mean_gate = (sum(mg_list) - mg_list[exclude_b]) / float(max(B_peer, 1))
        act_pa = (sum(a05_list) - a05_list[exclude_b]) / float(max(B_peer, 1))

        if int(loo_cache["n_active"]) == 0:
            return (
                torch.zeros((M, H, D), dtype=torch.float32, device=device),
                torch.zeros((M, self.d_val), dtype=torch.float32, device=device),
                torch.zeros((M,), dtype=torch.float32, device=device),
                {
                    "mean_gate": mean_gate, "active_per_agent": 0.0,
                    "n_active": 0.0, "n_novel_reps": 0.0, "n_overflow_reps": 0.0,
                    "n_evicted": 0.0, "n_skipped": 0.0,
                    "n_merged": 0.0, "n_false_merges": 0.0, "overflow_frac": 0.0,
                },
                None,
            )

        free_idx = loo_cache["free_idx"]
        n_free = int(loo_cache["n_free"])
        n_merged = 0
        n_overflow_reps = 0
        n_evicted = 0
        n_skipped = 0

        # Stage A: exact filtered KV-packed scatter of pre-matched peer tokens
        m_b_all = loo_cache["m_b"]
        n_m_peer = 0
        if m_b_all.numel() > 0:
            keep_m = m_b_all != exclude_b
            if keep_m.any():
                mb = m_b_all[keep_m]
                peer_b_m = mb - (mb > exclude_b).long()
                ts = loo_cache["m_slots"][keep_m]
                d_occ = d_occ.index_put((peer_b_m, ts), loo_cache["m_g"][keep_m], accumulate=True)
                d_num_KV = d_num_KV.index_put((peer_b_m, ts), loo_cache["m_gkv"][keep_m], accumulate=True)
                n_m_peer = int(peer_b_m.numel())
                n_merged += n_m_peer

        # Stage B: slice precomputed intra_match_rem for remaining peer tokens
        r_b_all = loo_cache["r_b"]
        r_sel = torch.nonzero(r_b_all != exclude_b, as_tuple=False).squeeze(-1)
        n_rem = int(r_sel.numel())
        n_active = n_m_peer + n_rem
        n_novel_reps = n_rem

        if n_rem > 0:
            rb = r_b_all[r_sel]
            rem_b = rb - (rb > exclude_b).long()
            rem_g = loo_cache["r_g"][r_sel]
            rem_gkv = loo_cache["r_gkv"][r_sel]

            if n_rem > 1:
                with torch.no_grad():
                    tril_match = loo_cache["intra_match_rem"][r_sel][:, r_sel].tril(diagonal=-1)
                    has_prev = tril_match.any(dim=-1)
                    first_prev = tril_match.float().argmax(dim=-1)
                    hp_fp = torch.stack((has_prev.long(), first_prev), dim=0).cpu().tolist()
                    has_prev_cpu, first_prev_cpu = hp_fp[0], hp_fp[1]
                    rep_map = list(range(n_rem))
                    roots_n = 0
                    root_to_gid: dict[int, int] = {}
                    group_ids = [0] * n_rem
                    for i in range(n_rem):
                        if has_prev_cpu[i]:
                            r = rep_map[first_prev_cpu[i]]
                            rep_map[i] = r
                            group_ids[i] = root_to_gid[r]
                        else:
                            root_to_gid[i] = roots_n
                            roots_n += 1
                            group_ids[i] = root_to_gid[i]
                    n_merged += n_rem - roots_n
                    group_t = torch.tensor(group_ids, device=device, dtype=torch.long)
                n_novel_reps = roots_n
            else:
                group_t = torch.arange(n_rem, device=device, dtype=torch.long)
                n_novel_reps = n_rem

            if n_free >= n_novel_reps:
                chosen_slots = free_idx[group_t]
                d_occ = d_occ.index_put((rem_b, chosen_slots), rem_g, accumulate=True)
                d_num_KV = d_num_KV.index_put((rem_b, chosen_slots), rem_gkv, accumulate=True)
            elif self.overflow_mode == "priority_evict":
                d_occ, d_num_KV, evict_mask, n_overflow_reps, n_evicted, n_skipped = self._route_priority_evict(
                    M=M,
                    occ_pre=occ_pre,
                    free_idx=free_idx,
                    n_free=n_free,
                    rem_b=rem_b,
                    rem_g=rem_g,
                    rem_gkv=rem_gkv,
                    group_t=group_t,
                    n_novel_reps=n_novel_reps,
                    d_occ=d_occ,
                    d_num_KV=d_num_KV,
                )
            else:
                if n_free > 0:
                    in_free = group_t < n_free
                    if in_free.any():
                        f_slots = free_idx[group_t[in_free]]
                        d_occ = d_occ.index_put((rem_b[in_free], f_slots), rem_g[in_free], accumulate=True)
                        d_num_KV = d_num_KV.index_put((rem_b[in_free], f_slots), rem_gkv[in_free], accumulate=True)
                    ov_mask = ~in_free
                    n_overflow_reps = n_novel_reps - n_free
                else:
                    ov_mask = torch.ones(n_rem, device=device, dtype=torch.bool)
                    n_overflow_reps = n_novel_reps

                ov_b = rem_b[ov_mask]
                ov_k = loo_cache["r_k"][r_sel][ov_mask]
                ov_kv = loo_cache["r_kv"][r_sel][ov_mask]
                ov_g = rem_g[ov_mask]
                n_ov = int(ov_b.numel())
                if n_ov > 0:
                    occ_f = occ_pre.float()
                    occ_mask = (occ_f > 1e-6).to(torch.float32)
                    K_all = F.normalize(
                        (num_K_pre[:, :3].float() / occ_f.clamp_min(1e-6)[:, None, None]) * occ_mask[:, None, None]
                        + seed_K[:, :3] * (1.0 - occ_mask)[:, None, None],
                        dim=-1,
                        eps=1e-6,
                    )
                    sim = torch.matmul(ov_k[:, :3].reshape(n_ov, 3 * D), K_all.reshape(M, 3 * D).transpose(0, 1)) / 3.0
                    assert self.log_tau_route is not None and self.log_beta is not None and self.overflow_skip_bias is not None
                    tau = F.softplus(self.log_tau_route).clamp(0.02, 0.50)
                    beta = F.softplus(self.log_beta).clamp(1.0, 20.0)
                    slot_logits = (sim / tau) - beta * occ_f.unsqueeze(0) + ov_g.clamp_min(1e-4).log().unsqueeze(-1)
                    skip_col = self.overflow_skip_bias.expand(n_ov, 1)
                    w_all = sparsemax_last_dim(torch.cat((slot_logits, skip_col), dim=-1))
                    w_slots = w_all[:, :-1] * ov_g.unsqueeze(-1)
                    d_occ = d_occ.index_add(0, ov_b, w_slots)
                    kv_list = []
                    zero_kv = torch.zeros((M, d_kv), dtype=torch.float32, device=device)
                    for b_i in range(B_peer):
                        m_b = ov_b == b_i
                        if m_b.any():
                            kv_list.append(torch.matmul(w_slots[m_b].transpose(0, 1), ov_kv[m_b]))
                        else:
                            kv_list.append(zero_kv)
                    d_num_KV = d_num_KV + torch.stack(kv_list, dim=0)

        sum_KV = d_num_KV.sum(dim=0)
        stats = {
            "mean_gate": mean_gate,
            "active_per_agent": act_pa,
            "n_active": float(n_active),
            "n_novel_reps": float(n_novel_reps),
            "n_overflow_reps": float(n_overflow_reps),
            "n_evicted": float(n_evicted),
            "n_skipped": float(n_skipped),
            "n_merged": float(n_merged),
            "n_false_merges": 0.0,
            "overflow_frac": float(n_overflow_reps) / float(max(n_novel_reps, 1)),
        }
        return sum_KV[:, :d_k].view(M, H, D), sum_KV[:, d_k:], d_occ.sum(dim=0), stats, evict_mask

    def compute_wave_deltas(
        self,
        seed_K: torch.Tensor,               # (M, H, d_head)
        num_K_pre: torch.Tensor,            # (M, H, d_head)
        num_V_pre: torch.Tensor,            # (M, d_val)
        occ_pre: torch.Tensor,              # (M,)
        k_w: torch.Tensor,                  # (B, L, H, d_head)
        v_w: torch.Tensor,                  # (B, L, d_val)
        g_w: torch.Tensor,                  # (B, L) in [0, 1]
        *,
        enable_compaction: bool = False,
        compaction_threshold: float = COMPACTION_SIM_THRESHOLD,
        gate_floor: float = ACTIVE_GATE_FLOOR,
        token_pairs: torch.Tensor | None = None,   # optional (B, L, 2) long for false_merge_frac diagnostic
        slot_pairs_pre: torch.Tensor | None = None,  # optional (M, 2) long
        compute_stats: bool = True,
        return_per_agent: bool = True,
        wave_cache: dict[str, Any] | None = None,
        evict_out: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float], torch.Tensor | None]:
        """Wave deltas with always-on 0.02 floor, optional strict (K,V) compaction, and exact fractional stats."""
        B, L, H, D = k_w.shape
        d_k = H * D
        d_kv = d_k + self.d_val
        M = seed_K.shape[0]
        device = k_w.device

        free_idx = torch.nonzero(occ_pre.float() <= 1e-6, as_tuple=False).squeeze(-1)
        n_free = int(free_idx.numel())

        d_occ = torch.zeros((B, M), dtype=torch.float32, device=device)
        d_num_KV = torch.zeros((B, M, d_kv), dtype=torch.float32, device=device)
        slot_pairs_next = slot_pairs_pre.clone() if slot_pairs_pre is not None else None
        evict_mask: torch.Tensor | None = None

        if wave_cache is not None:
            n_active = int(wave_cache["n_active"])
            if n_active == 0:
                if evict_out is not None:
                    evict_out.append(None)
                if return_per_agent:
                    zK = torch.zeros((B, M, H, D), dtype=torch.float32, device=device)
                    zV = torch.zeros((B, M, self.d_val), dtype=torch.float32, device=device)
                    zO = d_occ
                else:
                    zK = torch.zeros((M, H, D), dtype=torch.float32, device=device)
                    zV = torch.zeros((M, self.d_val), dtype=torch.float32, device=device)
                    zO = torch.zeros((M,), dtype=torch.float32, device=device)
                return zK, zV, zO, {
                    "mean_gate": float(g_w.detach().mean().item()) if compute_stats else 0.0,
                    "active_per_agent": 0.0,
                    "n_active": 0.0,
                    "n_novel_reps": 0.0,
                    "n_overflow_reps": 0.0,
                    "n_evicted": 0.0,
                    "n_skipped": 0.0,
                    "n_merged": 0.0,
                    "n_false_merges": 0.0,
                    "overflow_frac": 0.0,
                }, slot_pairs_next
            act_b = wave_cache["act_b"]
            act_t = wave_cache["act_t"]
            k_act = wave_cache["k_act"]
            v_act = wave_cache["v_act"]
            g_act = wave_cache["g_act"]
            kv_act = wave_cache["kv_act"]
            gkv_act = wave_cache["gkv_act"]
            k_act_c = wave_cache["k_act_c"]
            vn_act = wave_cache["vn_act"]
        else:
            # Apply active floor on EVERY wave so near-zero filler never burns free slots.
            active_mask = g_w > gate_floor
            act_b, act_t = torch.nonzero(active_mask, as_tuple=True)
            n_active = int(act_b.numel())
            if n_active == 0:
                if evict_out is not None:
                    evict_out.append(None)
                if return_per_agent:
                    zK = torch.zeros((B, M, H, D), dtype=torch.float32, device=device)
                    zV = torch.zeros((B, M, self.d_val), dtype=torch.float32, device=device)
                    zO = d_occ
                else:
                    zK = torch.zeros((M, H, D), dtype=torch.float32, device=device)
                    zV = torch.zeros((M, self.d_val), dtype=torch.float32, device=device)
                    zO = torch.zeros((M,), dtype=torch.float32, device=device)
                return zK, zV, zO, {
                    "mean_gate": float(g_w.detach().mean().item()) if compute_stats else 0.0,
                    "active_per_agent": 0.0,
                    "n_active": 0.0,
                    "n_novel_reps": 0.0,
                    "n_overflow_reps": 0.0,
                    "n_evicted": 0.0,
                    "n_skipped": 0.0,
                    "n_merged": 0.0,
                    "n_false_merges": 0.0,
                    "overflow_frac": 0.0,
                }, slot_pairs_next
            k_act = k_w[act_b, act_t]   # (N_act, H, D)
            v_act = v_w[act_b, act_t]   # (N_act, d_val)
            g_act = g_w[act_b, act_t]   # (N_act,)
            kv_act = torch.cat((k_act.reshape(n_active, d_k), v_act), dim=-1)
            gkv_act = g_act[:, None] * kv_act
            k_act_c = k_act[:, :3].detach()
            vn_act = None
        p_act = token_pairs[act_b, act_t] if token_pairs is not None else None

        n_merged = 0
        n_false_merges = 0
        rem_idx = torch.arange(n_active, device=device, dtype=torch.long)

        # Stage A: optional strict joint (K, V) compaction against already-occupied slots
        if enable_compaction:
            if wave_cache is not None and wave_cache["s_base_slot"] is not None:
                with torch.no_grad():
                    base_occ = wave_cache["base_occ"]
                    occ_f = occ_pre.float()
                    changed_mask = (occ_f > 1e-6) & (
                        (occ_f != base_occ) | (num_K_pre[:, 0, 0].float() != wave_cache["base_K_sig"])
                    )
                    delta_idx = torch.nonzero(changed_mask, as_tuple=False).squeeze(-1)
                    s_slot = wave_cache["s_base_slot"].clone()
                    if delta_idx.numel() > 0:
                        occ_d = occ_f[delta_idx].clamp_min(1e-6)
                        K_d = F.normalize(num_K_pre[delta_idx, :3].detach().float() / occ_d[:, None, None], dim=-1, eps=1e-6)
                        V_d = num_V_pre[delta_idx].detach().float() / occ_d[:, None]
                        cos_k_d = torch.matmul(k_act_c.permute(1, 0, 2), K_d.permute(1, 2, 0)).min(dim=0).values
                        vn_d = F.normalize(V_d, dim=-1, eps=1e-6)
                        cos_v_d = torch.matmul(vn_act, vn_d.transpose(0, 1))
                        s_slot[:, delta_idx] = torch.minimum(cos_k_d, cos_v_d)
                    best_s, best_slot = s_slot.max(dim=-1)
                    matched = best_s >= compaction_threshold
                if matched.any():
                    m_idx = torch.nonzero(matched, as_tuple=False).squeeze(-1)
                    target_slots = best_slot[m_idx]
                    d_occ = d_occ.index_put((act_b[m_idx], target_slots), g_act[m_idx], accumulate=True)
                    d_num_KV = d_num_KV.index_put((act_b[m_idx], target_slots), gkv_act[m_idx], accumulate=True)
                    n_merged += int(m_idx.numel())
                    if p_act is not None and slot_pairs_next is not None:
                        src_p = p_act[m_idx]
                        tgt_p = slot_pairs_next[target_slots]
                        valid_tgt = tgt_p[:, 0] >= 0
                        diff = valid_tgt & ((src_p[:, 0] != tgt_p[:, 0]) | (src_p[:, 1] != tgt_p[:, 1]))
                        n_false_merges += int(diff.sum().item())
                    rem_idx = torch.nonzero(~matched, as_tuple=False).squeeze(-1)
            else:
                occ_idx, K_occ, V_occ, _ = self.effective_kv_occ(num_K_pre, num_V_pre, occ_pre)
                if occ_idx.numel() > 0:
                    with torch.no_grad():
                        # Strict min over content Heads 0..2 (excluding passage-tag Head 3 so boilerplate merges
                        # across passages and cancels Head-3 tag norm as C^{-1/2}) AND value cosine >= threshold
                        cos_k_h = torch.matmul(k_act_c.permute(1, 0, 2), K_occ[:, :3].detach().permute(1, 2, 0))
                        cos_k_min = cos_k_h.min(dim=0).values  # (N_act, N_occ)
                        if vn_act is None:
                            vn_act = F.normalize(v_act.detach(), dim=-1, eps=1e-6)
                        vn_occ = F.normalize(V_occ.detach(), dim=-1, eps=1e-6)
                        cos_v = torch.matmul(vn_act, vn_occ.transpose(0, 1))
                        s_joint = torch.minimum(cos_k_min, cos_v)
                        best_s, best_pos = s_joint.max(dim=-1)
                        matched = best_s >= compaction_threshold

                    if matched.any():
                        m_idx = torch.nonzero(matched, as_tuple=False).squeeze(-1)
                        target_slots = occ_idx[best_pos[m_idx]]
                        d_occ = d_occ.index_put((act_b[m_idx], target_slots), g_act[m_idx], accumulate=True)
                        d_num_KV = d_num_KV.index_put((act_b[m_idx], target_slots), gkv_act[m_idx], accumulate=True)
                        n_merged += int(m_idx.numel())
                        if p_act is not None and slot_pairs_next is not None:
                            src_p = p_act[m_idx]
                            tgt_p = slot_pairs_next[target_slots]
                            valid_tgt = tgt_p[:, 0] >= 0
                            diff = valid_tgt & ((src_p[:, 0] != tgt_p[:, 0]) | (src_p[:, 1] != tgt_p[:, 1]))
                            n_false_merges += int(diff.sum().item())
                        rem_idx = torch.nonzero(~matched, as_tuple=False).squeeze(-1)

        n_rem = int(rem_idx.numel())
        n_novel_reps = n_rem
        n_overflow_reps = 0
        n_evicted = 0
        n_skipped = 0

        if n_rem > 0:
            rem_b = act_b[rem_idx]
            rem_k = k_act[rem_idx]
            rem_v = v_act[rem_idx]
            rem_g = g_act[rem_idx]
            rem_kv = kv_act[rem_idx]
            rem_gkv = gkv_act[rem_idx]
            rem_p = p_act[rem_idx] if p_act is not None else None

            # Stage B: intra-wave strict joint (K, V) deduplication over content Heads 0..2 + V
            if enable_compaction and n_rem > 1:
                with torch.no_grad():
                    if wave_cache is not None and wave_cache["intra_match_full"] is not None:
                        tril_match = wave_cache["intra_match_full"][rem_idx][:, rem_idx].tril(diagonal=-1)
                    else:
                        cos_k_h = torch.matmul(rem_k[:, :3].detach().permute(1, 0, 2), rem_k[:, :3].detach().permute(1, 2, 0))
                        cos_k_min = cos_k_h.min(dim=0).values  # (n_rem, n_rem)
                        vn = vn_act[rem_idx] if vn_act is not None else F.normalize(rem_v.detach(), dim=-1, eps=1e-6)
                        cos_v = torch.matmul(vn, vn.transpose(0, 1))
                        s_intra = torch.minimum(cos_k_min, cos_v)
                        tril_match = (s_intra >= compaction_threshold).tril(diagonal=-1)  # strictly j < i
                    has_prev = tril_match.any(dim=-1)
                    first_prev = tril_match.float().argmax(dim=-1)  # index of earliest matching j < i
                    # Single MPS->CPU sync for chain resolution
                    hp_fp = torch.stack((has_prev.long(), first_prev), dim=0).cpu().tolist()
                    has_prev_cpu, first_prev_cpu = hp_fp[0], hp_fp[1]
                    rep_map = list(range(n_rem))
                    roots: list[int] = []
                    root_to_gid: dict[int, int] = {}
                    group_ids = [0] * n_rem
                    for i in range(n_rem):
                        if has_prev_cpu[i]:
                            r = rep_map[first_prev_cpu[i]]
                            rep_map[i] = r
                            group_ids[i] = root_to_gid[r]
                        else:
                            root_to_gid[i] = len(roots)
                            roots.append(i)
                            group_ids[i] = root_to_gid[i]
                    n_intra_merged = n_rem - len(roots)
                    n_merged += n_intra_merged
                    if rem_p is not None and n_intra_merged > 0:
                        rem_p_cpu = rem_p.cpu().tolist()
                        for i in range(n_rem):
                            if rep_map[i] != i and rem_p_cpu[i] != rem_p_cpu[rep_map[i]]:
                                n_false_merges += 1
                    group_t = torch.tensor(group_ids, device=device, dtype=torch.long)
                    roots_t = torch.tensor(roots, device=device, dtype=torch.long)
                n_novel_reps = len(roots)
            else:
                group_t = torch.arange(n_rem, device=device, dtype=torch.long)
                roots_t = group_t
                n_novel_reps = n_rem

            if n_free >= n_novel_reps:
                chosen_slots = free_idx[group_t]  # maps each member to its root's dedicated free slot
                d_occ = d_occ.index_put((rem_b, chosen_slots), rem_g, accumulate=True)
                d_num_KV = d_num_KV.index_put((rem_b, chosen_slots), rem_gkv, accumulate=True)
                if rem_p is not None and slot_pairs_next is not None:
                    slot_pairs_next[free_idx[:n_novel_reps]] = rem_p[roots_t]
            elif self.overflow_mode == "priority_evict":
                d_occ, d_num_KV, evict_mask, n_overflow_reps, n_evicted, n_skipped = self._route_priority_evict(
                    M=M,
                    occ_pre=occ_pre,
                    free_idx=free_idx,
                    n_free=n_free,
                    rem_b=rem_b,
                    rem_g=rem_g,
                    rem_gkv=rem_gkv,
                    group_t=group_t,
                    n_novel_reps=n_novel_reps,
                    d_occ=d_occ,
                    d_num_KV=d_num_KV,
                    roots_t=roots_t,
                    rem_p=rem_p,
                    slot_pairs_next=slot_pairs_next,
                )
            else:
                # Legacy sparsemax overflow: partial scatter into remaining free slots first, then sparsemax routing
                if n_free > 0:
                    in_free = group_t < n_free
                    if in_free.any():
                        f_slots = free_idx[group_t[in_free]]
                        d_occ = d_occ.index_put((rem_b[in_free], f_slots), rem_g[in_free], accumulate=True)
                        d_num_KV = d_num_KV.index_put((rem_b[in_free], f_slots), rem_gkv[in_free], accumulate=True)
                        if rem_p is not None and slot_pairs_next is not None:
                            slot_pairs_next[free_idx[:n_free]] = rem_p[roots_t[:n_free]]
                    ov_mask = ~in_free
                    n_overflow_reps = n_novel_reps - n_free
                else:
                    ov_mask = torch.ones(n_rem, device=device, dtype=torch.bool)
                    n_overflow_reps = n_novel_reps

                ov_b = rem_b[ov_mask]
                ov_k = rem_k[ov_mask]
                ov_kv = rem_kv[ov_mask]
                ov_g = rem_g[ov_mask]
                n_ov = int(ov_b.numel())
                if n_ov > 0:
                    occ_f = occ_pre.float()
                    occ_mask = (occ_f > 1e-6).to(torch.float32)
                    K_all = F.normalize(
                        (num_K_pre[:, :3].float() / occ_f.clamp_min(1e-6)[:, None, None]) * occ_mask[:, None, None]
                        + seed_K[:, :3] * (1.0 - occ_mask)[:, None, None],
                        dim=-1,
                        eps=1e-6,
                    )
                    sim = torch.matmul(ov_k[:, :3].reshape(n_ov, 3 * D), K_all.reshape(M, 3 * D).transpose(0, 1)) / 3.0
                    assert self.log_tau_route is not None and self.log_beta is not None and self.overflow_skip_bias is not None
                    tau = F.softplus(self.log_tau_route).clamp(0.02, 0.50)
                    beta = F.softplus(self.log_beta).clamp(1.0, 20.0)
                    slot_logits = (sim / tau) - beta * occ_f.unsqueeze(0) + ov_g.clamp_min(1e-4).log().unsqueeze(-1)
                    skip_col = self.overflow_skip_bias.expand(n_ov, 1)
                    w_all = sparsemax_last_dim(torch.cat((slot_logits, skip_col), dim=-1))
                    w_slots = w_all[:, :-1] * ov_g.unsqueeze(-1)  # (n_ov, M)

                    if return_per_agent:
                        d_occ = d_occ.index_add(0, ov_b, w_slots)
                        kv_list = []
                        zero_kv = torch.zeros((M, d_kv), dtype=torch.float32, device=device)
                        for b_i in range(B):
                            m_b = ov_b == b_i
                            if m_b.any():
                                kv_list.append(torch.matmul(w_slots[m_b].transpose(0, 1), ov_kv[m_b]))
                            else:
                                kv_list.append(zero_kv)
                        d_num_KV = d_num_KV + torch.stack(kv_list, dim=0)
                    else:
                        # Single KV-packed matmul across all overflow tokens
                        d_occ[0] = d_occ[0] + w_slots.sum(dim=0)
                        d_num_KV[0] = d_num_KV[0] + torch.matmul(w_slots.transpose(0, 1), ov_kv)

        if evict_out is not None:
            evict_out.append(evict_mask)
        stats = {
            "mean_gate": float(g_w.detach().mean().item()) if compute_stats else 0.0,
            "active_per_agent": (
                float((g_w.detach() > 0.05).float().sum().item()) / float(max(B, 1)) if compute_stats else 0.0
            ),
            "n_active": float(n_active),
            "n_novel_reps": float(n_novel_reps),
            "n_overflow_reps": float(n_overflow_reps),
            "n_evicted": float(n_evicted),
            "n_skipped": float(n_skipped),
            "n_merged": float(n_merged),
            "n_false_merges": float(n_false_merges),
            "overflow_frac": float(n_overflow_reps) / float(max(n_novel_reps, 1)),
        }
        if return_per_agent:
            return d_num_KV[:, :, :d_k].view(B, M, H, D), d_num_KV[:, :, d_k:], d_occ, stats, slot_pairs_next
        sum_KV = d_num_KV.sum(dim=0)
        return sum_KV[:, :d_k].view(M, H, D), sum_KV[:, d_k:], d_occ.sum(dim=0), stats, slot_pairs_next


class TokenLandingReader(nn.Module):
    """Two-hop conjunctive reader (Hop-1 entity->tag causal bridge + Hop-2 syntax-AND-tag readout)."""

    def __init__(
        self,
        name: str,
        d_model: int = 640,
        n_heads: int = 4,
        d_head: int = 64,
        d_val: int = 640,
        init_res_gate: float = 0.30,
        use_tag_reset: bool = True,
        value_mode: str = "id_lowrank",
        val_rank: int = 64,
        enable_hop1: bool | None = None,
        has_prev_depth: bool = False,
        freeze_read: bool = False,
    ) -> None:
        super().__init__()
        if n_heads != 4:
            raise ValueError(f"TokenLandingReader requires n_heads=4, got {n_heads}")
        if value_mode not in ("id_lowrank", "full"):
            raise ValueError(f"Unsupported value_mode={value_mode!r}")
        if value_mode == "id_lowrank" and d_val != d_model:
            raise ValueError(f"value_mode='id_lowrank' requires d_val == d_model, got d_val={d_val}, d_model={d_model}")
        self.name = name
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_key = n_heads * d_head
        self.d_val = d_val
        self.use_tag_reset = bool(use_tag_reset)
        self.value_mode = value_mode
        self.val_rank = int(val_rank)
        self.enable_hop1 = (name not in ("0", "post")) if enable_hop1 is None else bool(enable_hop1)
        self.has_prev_depth = bool(has_prev_depth)
        self.freeze_read = bool(freeze_read)

        # Hop 1: symmetric self-indexed entity/topic query (tied to depth_banks[d].write_entity_key)
        # pulling passage tags (Head 3). +log(n_alive) scales null with board density across N=4..128.
        if self.enable_hop1:
            self.hop1_scale: nn.Parameter | None = nn.Parameter(torch.tensor(18.0, dtype=torch.float32))
            self.hop1_null_logit: nn.Parameter | None = nn.Parameter(torch.tensor(5.5, dtype=torch.float32))
            self.hop1_df_damp: nn.Parameter | None = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.hop1_token_gate: nn.Linear | None = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.hop1_token_gate.weight)
            nn.init.constant_(self.hop1_token_gate.bias, -4.0 if name == "0" else -2.0)
            if self.use_tag_reset:
                self.tag_reset_gate: nn.Linear | None = nn.Linear(d_model, 1, bias=True)
                nn.init.zeros_(self.tag_reset_gate.weight)
                nn.init.constant_(self.tag_reset_gate.bias, -5.0)
                self.depth_keep_logit: nn.Parameter | None = (
                    nn.Parameter(torch.tensor(4.0, dtype=torch.float32)) if self.has_prev_depth else None
                )
            else:
                self.tag_reset_gate = None
                self.depth_keep_logit = None
        else:
            self.hop1_scale = None
            self.hop1_null_logit = None
            self.hop1_df_damp = None
            self.hop1_token_gate = None
            self.tag_reset_gate = None
            self.depth_keep_logit = None
        self.log_u_sat_eps = nn.Parameter(torch.tensor(math.log(math.expm1(0.002)), dtype=torch.float32))

        # Hop 2: conjunctive single-softmax readout combining Heads 0..1 (local syntax) + Head 3 (passage tag)
        # 6x-slope softplus parameterization starts safely at 2.0 (no step-0 hijack) and reaches 14+ quickly.
        self.read_key = Projection(d_model, 2 * d_head, bias=False)
        self.head_scale = nn.Parameter(torch.full((2,), 6.0, dtype=torch.float32))
        self.log_tag_scale = nn.Parameter(torch.tensor(math.log(math.expm1(2.0 / 6.0)), dtype=torch.float32))
        self.null_read_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.null_read_proj = nn.Linear(d_model, 1, bias=False)
        nn.init.zeros_(self.null_read_proj.weight)
        self.log_df_damp = nn.Parameter(torch.tensor(-0.85, dtype=torch.float32))

        self.res_gate = nn.Parameter(torch.tensor(float(init_res_gate), dtype=torch.float32))
        self.read_bias = nn.Parameter(torch.zeros((d_model if value_mode == "id_lowrank" else d_val,), dtype=torch.float32))

        if value_mode == "id_lowrank":
            # v8.1 Identity-Anchored Low-Rank Readout:
            # Preserves exact 640-d lossless identity copy for all 262k vocab tokens via scalar id_gain,
            # plus a context-gated rank-r residual (e.g. leading-space stripping on Token 0) that cannot
            # overfit the remaining (640 - r) orthogonal embedding dimensions.
            r = max(1, min(self.val_rank, d_model))
            init_gain = 2.0 if name == "post" else 0.5
            self.log_id_gain: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(math.expm1(init_gain)), dtype=torch.float32)
            )
            self.read_lr_down: nn.Linear | None = nn.Linear(d_val, r, bias=False)
            nn.init.orthogonal_(self.read_lr_down.weight)
            self.read_lr_ctx_gate: nn.Linear | None = nn.Linear(d_model, r, bias=True)
            nn.init.zeros_(self.read_lr_ctx_gate.weight)
            nn.init.zeros_(self.read_lr_ctx_gate.bias)
            self.read_lr_up: nn.Linear | None = nn.Linear(r, d_model, bias=False)
            nn.init.zeros_(self.read_lr_up.weight)
            self.read_expand: nn.Linear | None = None
            self.vec_read_gate: nn.Linear | None = None
        else:
            # Legacy full-matrix readout
            self.log_id_gain = None
            self.read_lr_down = None
            self.read_lr_ctx_gate = None
            self.read_lr_up = None
            self.read_expand = nn.Linear(d_val, d_model, bias=False)
            self.vec_read_gate = nn.Linear(d_model, d_val, bias=True)
            nn.init.zeros_(self.vec_read_gate.weight)
            nn.init.zeros_(self.vec_read_gate.bias)

        # Post-norm landing gets match-and-coherence-gated residual erasure (exact 0 on empty board)
        if name == "post":
            self.post_erase_gate: nn.Linear | None = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.post_erase_gate.weight)
            nn.init.constant_(self.post_erase_gate.bias, -2.0)
            if value_mode == "full":
                self.post_erase_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
                nn.init.eye_(self.post_erase_proj.weight)
            else:
                # Pure scalar convex attenuation (1 - erase) * h_f: zero 640x640 vocabulary overfit
                self.post_erase_proj = None
        else:
            self.post_erase_gate = None
            self.post_erase_proj = None

        if self.freeze_read:
            with torch.no_grad():
                self.res_gate.zero_()
            if not self.enable_hop1:
                for p in self.parameters():
                    p.requires_grad_(False)
            else:
                self.res_gate.requires_grad_(False)

    @torch.no_grad()
    def init_aligned(
        self,
        write_key_mod: Projection,
        write_val_weight: torch.Tensor | None,
    ) -> None:
        """Align step-0 local read keys (and legacy read_expand when present)."""
        self.read_key.load_state_dict(write_key_mod.state_dict())
        if self.read_expand is not None and write_val_weight is not None:
            self.read_expand.weight.copy_(write_val_weight.detach().float().transpose(0, 1))

    def effective_tag_scale(self) -> torch.Tensor:
        return (6.0 * F.softplus(self.log_tag_scale)).clamp(0.5, 40.0)

    def effective_u_sat_eps(self) -> torch.Tensor:
        return F.softplus(self.log_u_sat_eps).clamp(1e-4, 0.25)

    def effective_id_gain(self) -> torch.Tensor:
        assert self.log_id_gain is not None
        return F.softplus(self.log_id_gain).clamp(0.0, 8.0)

    def read_batched(
        self,
        hidden: torch.Tensor,                   # (B, T, d_model)
        K_occ: torch.Tensor | None,             # (B, n_max, 4, d_head) or None
        V_occ: torch.Tensor | None,             # (B, n_max, d_val)
        occ_b: torch.Tensor | None,             # (B, n_max)
        valid_m: torch.Tensor | None,           # (B, n_max) bool or None
        *,
        entity_key_mod: nn.Module,              # tied depth_banks[d].write_entity_key for symmetric Hop-1
        depth_mean: torch.Tensor | None = None,
        whiten_U: torch.Tensor | None = None,
        whiten_scale: torch.Tensor | None = None,
        u_prev_depth: torch.Tensor | None = None,  # (B, T, d_head) cumulative tag from earlier depths this step
        u_prev_time: torch.Tensor | None = None,   # (B, 1, d_head) cumulative tag at this landing from prior KV steps
        record_probe: bool = False,
    ) -> tuple[torch.Tensor, float | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Two-hop conjunctive cross-attention with causal tag bridge and value-coherence guard."""
        if self.freeze_read and not self.enable_hop1:
            last_u = hidden.new_zeros((hidden.shape[0], self.d_head), dtype=torch.float32) if record_probe else None
            return hidden, None, None, u_prev_depth, u_prev_time, last_u
        if K_occ is None or K_occ.shape[1] == 0:
            return hidden, 1.0, None, u_prev_depth, u_prev_time, None

        B, T, _ = hidden.shape
        D = self.d_head
        h_f = hidden.float()
        h_key_in = (h_f - depth_mean.view(1, 1, -1)) if depth_mean is not None else h_f
        h_key_in = _apply_whiten(h_key_in, whiten_U, whiten_scale)
        h_n = F.rms_norm(h_key_in, (self.d_model,), eps=1e-6)
        h_gate_n = F.rms_norm(h_f, (self.d_model,), eps=1e-6)

        occ_eff = occ_b / (occ_b + 0.25)  # (B, N)
        dead = occ_b <= 1e-6
        if valid_m is not None:
            dead = dead | (~valid_m)
        n_alive = (~dead).to(h_f.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, 1)
        log_n_occ = torch.log(n_alive).unsqueeze(1)                                # (B, 1, 1)
        log_occ_base = occ_eff.clamp_min(1e-7).log()  # (B, N)
        log1p_occ = torch.log1p(occ_b)                # (B, N)

        # ---- Hop 1: Symmetric self-indexed Head 2 query -> pull unnormalized passage tag Head 3 ----
        # Disabled on context-blind L0 (v8.2) and post-norm (L18); contextual R7/R14 own the clean tag accumulator.
        K_tag = K_occ[:, :, 3, :]  # (B, N, D) (unnormalized!)
        if not self.enable_hop1:
            u_cum_out = u_prev_depth
            u_time_next = None
        else:
            assert self.hop1_scale is not None and self.hop1_null_logit is not None
            assert self.hop1_df_damp is not None and self.hop1_token_gate is not None
            Q_ent = F.normalize(entity_key_mod(h_n), dim=-1, eps=1e-6)  # (B, T, D)
            K_ent = K_occ[:, :, 2, :]                                    # (B, N, D)
            h1_scale = self.hop1_scale.clamp(1.0, 40.0)
            h1_df = F.softplus(self.hop1_df_damp)
            h1_log_occ = (log_occ_base - h1_df * log1p_occ).unsqueeze(1)  # (B, 1, N)
            h1_logits = (torch.matmul(Q_ent, K_ent.transpose(-2, -1)) * h1_scale + h1_log_occ).masked_fill(
                dead.unsqueeze(1), -1e9
            )
            h1_null = (self.hop1_null_logit + log_n_occ).expand(B, T, 1)
            p_h1 = F.softmax(torch.cat((h1_logits, h1_null), dim=-1), dim=-1)[..., :-1]  # (B, T, N)
            u_bar = torch.matmul(p_h1, K_tag)  # (B, T, D)
            # Cubic purity weight ||u_bar||^2 crushes noisy tokens & C-merged boilerplate as C^{-3/2},
            # while learnable small u_sat_eps (~0.002) prevents N=128 norm crushing in sat_norm.
            u_purity = u_bar.square().sum(dim=-1, keepdim=True)  # (B, T, 1)
            w_tok = torch.sigmoid(self.hop1_token_gate(h_gate_n))  # (B, T, 1)
            u_step = w_tok * u_purity * u_bar  # (B, T, D)
            if self.tag_reset_gate is not None:
                r_logits = self.tag_reset_gate(h_gate_n)  # (B, T, 1)
                u_cum_local = _gated_causal_scan(u_step, r_logits, u_prev_time)
                if u_prev_depth is None:
                    u_cum_out = u_cum_local
                else:
                    d_keep = (
                        torch.sigmoid(self.depth_keep_logit) if self.depth_keep_logit is not None else 1.0
                    ) * torch.sigmoid(-r_logits.clamp(-8.0, 8.0))
                    u_cum_out = d_keep * u_prev_depth + u_cum_local
            else:
                u_cum_local = torch.cumsum(u_step, dim=1)  # strictly causal over t' <= t
                if u_prev_time is not None:
                    u_cum_local = u_cum_local + u_prev_time
                u_cum_out = u_cum_local if u_prev_depth is None else (u_prev_depth + u_cum_local)
            u_time_next = u_cum_local[:, -1:, :].detach()
        if u_cum_out is None:
            u_hat = h_f.new_zeros((B, T, D))
        else:
            u_norm = torch.sqrt(u_cum_out.square().sum(dim=-1, keepdim=True) + 1e-8)
            u_hat = u_cum_out / (u_norm + self.effective_u_sat_eps())  # (B, T, D), scale-safe sat_norm (exact 0 when u_cum=0)

        # ---- Hop 2: ONE conjunctive softmax combining local syntax (Heads 0..1) AND passage tag (Head 3) ----
        Q_loc = F.normalize(self.read_key(h_n).view(B, T, 2, D), dim=-1, eps=1e-6)  # (B, T, 2, D)
        K_loc = K_occ[:, :, :2, :]                                                  # (B, N, 2, D)
        loc_scales = self.head_scale.clamp(1.0, 40.0).view(1, 2, 1, 1)
        # (B, 2, T, D) @ (B, 2, D, N) -> (B, 2, T, N) -> sum over the 2 local syntax heads -> (B, T, N)
        s_loc = (torch.matmul(Q_loc.transpose(1, 2), K_loc.permute(0, 2, 3, 1)) * loc_scales).sum(dim=1)
        tag_scale = self.effective_tag_scale()
        s_tag = torch.matmul(u_hat, K_tag.transpose(-2, -1)) * tag_scale  # (B, T, N)

        df_damp = F.softplus(self.log_df_damp)
        log_occ = (log_occ_base - df_damp * log1p_occ).unsqueeze(1)  # (B, 1, N)
        eff_logits = (s_loc + s_tag + log_occ).masked_fill(dead.unsqueeze(1), -1e9)
        # Partition-invariant null baseline log(sum_{alive} exp(s_tag_j)):
        # - On donor boards (u_hat=0): equals log(n_alive) -> exact N=4..128 donor scale invariance.
        # - On matched boards: equals tag_scale + log(~right-passage slots) at BOTH N=4 and N=128,
        #   canceling +tag_scale on right-passage slots so EOS abstention is never blocked by tag_scale.
        # - Detached so Hop-1 and tag_scale gradients remain purely constructive (zero -u_mag self-suppression).
        log_z_tag = torch.logsumexp(s_tag.detach().masked_fill(dead.unsqueeze(1), -1e9), dim=-1, keepdim=True)
        null_col = self.null_read_logit + self.null_read_proj(h_gate_n) + log_z_tag
        probs = F.softmax(torch.cat((eff_logits, null_col), dim=-1), dim=-1)  # (B, T, N+1)

        p_slots = probs[..., :-1]  # (B, T, N)
        non_null = (1.0 - probs[..., -1:]).clamp(0.0, 1.0)  # (B, T, 1)

        # Value readout + Value-Coherence Guard + context-conditioned 256d vector gate & soft amplitude limiter
        ctx = torch.matmul(p_slots, V_occ)  # (B, T, d_val)
        ctx_cond = ctx / non_null.clamp_min(1e-4)
        V_hat = F.normalize(V_occ, dim=-1, eps=1e-6)
        v_coh_vec = torch.matmul(p_slots, V_hat)  # (B, T, d_val)
        coh = (torch.sqrt(v_coh_vec.square().sum(dim=-1, keepdim=True) + 1e-8) / non_null.clamp_min(1e-4)).clamp(0.0, 1.0)
        coh_gate = coh.square()

        v_rms = torch.sqrt(ctx_cond.square().mean(dim=-1, keepdim=True) + 0.25)
        v_lim = ctx_cond / v_rms
        if self.value_mode == "id_lowrank":
            assert self.read_lr_down is not None and self.read_lr_ctx_gate is not None and self.read_lr_up is not None
            id_gain = self.effective_id_gain()
            lr_gate = torch.sigmoid(self.read_lr_ctx_gate(h_gate_n))
            raw_out = id_gain * v_lim + self.read_lr_up(lr_gate * self.read_lr_down(v_lim)) + self.read_bias.view(1, 1, -1)
            rms_raw = torch.sqrt(raw_out.square().mean(dim=-1, keepdim=True) + 1e-6)
            limited = raw_out / torch.sqrt(1.0 + (rms_raw / 6.0).square())
        else:
            assert self.vec_read_gate is not None and self.read_expand is not None
            vec_gate = torch.sigmoid(self.vec_read_gate(h_gate_n))  # (B, T, d_val)
            v_mod = vec_gate * (v_lim + self.read_bias.view(1, 1, -1))
            raw_out = self.read_expand(v_mod)  # (B, T, d_model)
            rms_raw = torch.sqrt(raw_out.square().mean(dim=-1, keepdim=True) + 1e-6)
            limited = raw_out / torch.sqrt(1.0 + (rms_raw / 4.0).square())
        # Outlier-robust host scale (Gemma-3 L7/L14 outlier channels make RMS 5.6x-20.8x larger than MAD)
        host_scale = (1.4826 * h_f.detach().abs().median(dim=-1, keepdim=True).values).clamp_min(1e-4)
        delta = torch.tanh(self.res_gate) * non_null * coh_gate * limited * host_scale

        if self.post_erase_gate is not None:
            erase = torch.sigmoid(self.post_erase_gate(h_gate_n)) * non_null * coh_gate * torch.tanh(self.res_gate).abs()
            erased = self.post_erase_proj(h_f) if self.post_erase_proj is not None else h_f
            delta = delta - erase * erased

        out = hidden + delta.to(hidden.dtype)
        null_mean = float(probs[..., -1].detach().mean().item()) if record_probe else None
        last_probs = probs[:, -1:, :].detach() if record_probe else None  # (B, 1, N+1)
        last_u_hat = u_hat[:, -1, :].detach() if record_probe else None   # (B, D)
        return out, null_mean, last_probs, u_cum_out, u_time_next, last_u_hat


class TokenSlotBank(nn.Module):
    """Complete Token-Level Discrete Slot Bank (10.52 MiB O(1) BF16 board at M=2048, d_val=640, 3 depths, 4 landings)."""

    def __init__(
        self,
        d_model: int = 640,
        n_heads: int = 4,
        d_head: int = 64,
        d_val: int = 640,
        num_bank_slots: int = 2048,
        depths: tuple[int, ...] = DEFAULT_DEPTHS,
        water_level: float = 8.0,
        enable_compaction: bool = False,
        board_dtype: str = "bf16",
        use_bidir_ctx: bool = False,
        waterfill_window: int = 128,
        overflow_mode: str = "priority_evict",
        use_tag_reset: bool = True,
        val_res_kind: str = "linear",
        value_mode: str = "auto",
        val_rank: int = 64,
        r0_hop1: bool = False,
        r0_freeze_read: bool = True,
        r0_init_res_gate: float = 0.0,
        whiten_rank: int = 0,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_key = n_heads * d_head
        self.d_val = d_val
        self.num_bank_slots = num_bank_slots
        self.depths = tuple(int(d) for d in depths)
        if not self.depths or len(set(self.depths)) != len(self.depths):
            raise ValueError(f"depths must be a non-empty sequence of unique layer indices, got {depths!r}")
        self.n_depths = len(self.depths)
        self.depth_landings: tuple[str, ...] = tuple(str(d) for d in self.depths)
        self.landings: tuple[str, ...] = (*self.depth_landings, "post")
        self.landing_to_depth: dict[str, int] = {str(d): i for i, d in enumerate(self.depths)} | {
            "post": self.n_depths - 1
        }
        self.enable_compaction = bool(enable_compaction)
        self.board_dtype_name = str(board_dtype).lower().strip()
        self.board_dtype = resolve_board_dtype(self.board_dtype_name)
        self.use_bidir_ctx = bool(use_bidir_ctx)
        self.waterfill_window = int(waterfill_window)
        self.overflow_mode = str(overflow_mode)
        self.use_tag_reset = bool(use_tag_reset)
        self.val_res_kind = str(val_res_kind)
        if value_mode == "auto":
            resolved_vm = "id_lowrank" if d_val == d_model else "full"
        else:
            resolved_vm = str(value_mode)
        if resolved_vm not in ("id_lowrank", "full"):
            raise ValueError(f"Unsupported value_mode={value_mode!r}")
        if resolved_vm == "id_lowrank" and d_val != d_model:
            raise ValueError(f"value_mode='id_lowrank' requires d_val == d_model, got d_val={d_val}, d_model={d_model}")
        self.value_mode = resolved_vm
        self.val_rank = int(val_rank)
        self.r0_hop1 = bool(r0_hop1)
        self.r0_freeze_read = bool(r0_freeze_read)
        self.r0_init_res_gate = float(r0_init_res_gate)

        # Optional fixed-buffer unsupervised corpus mean-centering per depth (zero until calibrated)
        self.register_buffer("depth_mean", torch.zeros((self.n_depths, d_model), dtype=torch.float32))
        self.register_buffer("post_mean", torch.zeros((d_model,), dtype=torch.float32))
        self.whiten_rank = min(max(int(whiten_rank), 0), d_model)
        if self.whiten_rank > 0:
            self.register_buffer("depth_whiten_U", torch.zeros((self.n_depths, d_model, self.whiten_rank), dtype=torch.float32))
            self.register_buffer("depth_whiten_scale", torch.zeros((self.n_depths, self.whiten_rank), dtype=torch.float32))
            self.register_buffer("post_whiten_U", torch.zeros((d_model, self.whiten_rank), dtype=torch.float32))
            self.register_buffer("post_whiten_scale", torch.zeros((self.whiten_rank,), dtype=torch.float32))
        else:
            self.register_buffer("depth_whiten_U", None)
            self.register_buffer("depth_whiten_scale", None)
            self.register_buffer("post_whiten_U", None)
            self.register_buffer("post_whiten_scale", None)

        # Write value projection: frozen exact identity in v8.1 `id_lowrank` (zero vocabulary drift!)
        if self.value_mode == "id_lowrank":
            self.write_val_proj: nn.Linear | None = None
        else:
            self.write_val_proj = nn.Linear(d_model, d_val, bias=False)
            with torch.no_grad():
                if d_val == d_model:
                    nn.init.eye_(self.write_val_proj.weight)
                else:
                    g = torch.Generator().manual_seed(seed + 19)
                    w_v = torch.empty((d_val, d_model), dtype=torch.float32)
                    nn.init.orthogonal_(w_v, generator=g)
                    self.write_val_proj.weight.copy_(w_v)

        # Legacy bidirectional context mixer (disabled in v8+ for 100% causal streaming writes)
        if self.use_bidir_ctx:
            self.bidir_ctx: BidirectionalTokenContext | None = BidirectionalTokenContext(
                d_model=d_model, n_heads=n_heads, d_head=d_head
            )
        else:
            self.bidir_ctx = None

        self.register_buffer(
            "seed_K",
            _make_block_orthogonal_seeds(self.n_depths, num_bank_slots, n_heads, d_head, seed),
        )
        self.depth_banks = nn.ModuleList([
            TokenDepthBank(
                d_model=d_model,
                n_heads=n_heads,
                d_head=d_head,
                d_val=d_val,
                water_level=water_level,
                waterfill_window=self.waterfill_window,
                overflow_mode=self.overflow_mode,
                val_res_kind=self.val_res_kind,
                value_mode=self.value_mode,
            )
            for _ in range(self.n_depths)
        ])
        first_landing = self.depth_landings[0]
        self.readers = nn.ModuleDict({
            name: TokenLandingReader(
                name=name,
                d_model=d_model,
                n_heads=n_heads,
                d_head=d_head,
                d_val=d_val,
                init_res_gate=(
                    0.0 if (self.r0_freeze_read and name == first_landing)
                    else (self.r0_init_res_gate if name == first_landing else 0.30)
                ),
                use_tag_reset=self.use_tag_reset,
                value_mode=self.value_mode,
                val_rank=self.val_rank,
                enable_hop1=(name in self.depth_landings[1:]) or (self.r0_hop1 and name == first_landing),
                has_prev_depth=(
                    name in self.depth_landings
                    and (
                        self.landing_to_depth[name] >= 2
                        or (self.landing_to_depth[name] == 1 and self.r0_hop1)
                    )
                ),
                freeze_read=(self.r0_freeze_read and name == first_landing),
            )
            for name in self.landings
        })
        self.align_init()
        if self.r0_freeze_read and not self.r0_hop1:
            for p in self.depth_banks[0].parameters():
                p.requires_grad_(False)

    def _device(self) -> torch.device:
        return self.seed_K.device

    def sync_whiten_buffers_from_state_dict(self, state_dict: dict[str, torch.Tensor]) -> int:
        """Align optional ZCA whitening buffers with `state_dict` before strict checkpoint loading."""
        device = self._device()
        u_ckpt = state_dict.get("depth_whiten_U")
        if u_ckpt is not None and u_ckpt.ndim == 3 and u_ckpt.shape[-1] > 0:
            r = int(u_ckpt.shape[-1])
            self.whiten_rank = r
            self.register_buffer("depth_whiten_U", torch.zeros((self.n_depths, self.d_model, r), dtype=torch.float32, device=device))
            self.register_buffer("depth_whiten_scale", torch.zeros((self.n_depths, r), dtype=torch.float32, device=device))
            self.register_buffer("post_whiten_U", torch.zeros((self.d_model, r), dtype=torch.float32, device=device))
            self.register_buffer("post_whiten_scale", torch.zeros((r,), dtype=torch.float32, device=device))
            return r
        self.whiten_rank = 0
        for attr in ("depth_whiten_U", "depth_whiten_scale", "post_whiten_U", "post_whiten_scale"):
            self.register_buffer(attr, None)
        return 0

    @torch.no_grad()
    def set_water_level(self, water_level: float) -> None:
        """Set the surprisal-budget water_level buffer identically across all depth banks."""
        wl = float(water_level)
        for db in self.depth_banks:
            db.water_level.fill_(wl)

    @torch.no_grad()
    def align_init(self) -> None:
        """Align step-0 reader keys (and legacy read_expand with W_val^T when present)."""
        w_val = self.write_val_proj.weight if self.write_val_proj is not None else None
        for name in self.landings:
            d_idx = self.landing_to_depth[name]
            self.readers[name].init_aligned(
                self.depth_banks[d_idx].write_key,
                w_val,
            )

    @torch.no_grad()
    def calibrate_depth_means(
        self,
        host: nn.Module,
        token_ids_list: list[list[int]],
        *,
        batch_size: int = 16,
        whiten_eps: float = 1e-3,
    ) -> dict[str, Any]:
        """Unsupervised one-time mean-centering (and optional low-rank ZCA whitening) across unlabelled passages."""
        device = self._device()
        sum_h = [torch.zeros((self.d_model,), dtype=torch.float64) for _ in range(self.n_depths)]
        sum_post = torch.zeros((self.d_model,), dtype=torch.float64)
        do_whiten = self.whiten_rank > 0
        sum_hh = (
            [torch.zeros((self.d_model, self.d_model), dtype=torch.float64) for _ in range(self.n_depths)]
            if do_whiten
            else None
        )
        sum_pp = torch.zeros((self.d_model, self.d_model), dtype=torch.float64) if do_whiten else None
        total_toks = 0

        for s in range(0, len(token_ids_list), batch_size):
            batch_ids = token_ids_list[s : s + batch_size]
            cap = self.capture_passage_tokens(host, batch_ids, compute_surprisal=False)
            vm = cap["valid_mask"]
            n_v = int(vm.sum().item())
            if n_v == 0:
                continue
            for d_i in range(self.n_depths):
                x_d = cap["hidden"][d_i][vm].float().detach().cpu().double()
                sum_h[d_i] += x_d.sum(dim=0)
                if sum_hh is not None:
                    sum_hh[d_i] += torch.matmul(x_d.transpose(0, 1), x_d)
            x_p = cap["last_raw"][vm].float().detach().cpu().double()
            sum_post += x_p.sum(dim=0)
            if sum_pp is not None:
                sum_pp += torch.matmul(x_p.transpose(0, 1), x_p)
            total_toks += n_v

        whiten_active_modes: list[int] = []
        if total_toks > 0:
            for d_i in range(self.n_depths):
                self.depth_mean[d_i].copy_((sum_h[d_i] / float(total_toks)).to(device=device, dtype=torch.float32))
                if do_whiten and sum_hh is not None and self.depth_whiten_U is not None and self.depth_whiten_scale is not None:
                    u_d, sc_d = _fit_lowrank_whiten(
                        sum_h[d_i], sum_hh[d_i], total_toks, self.whiten_rank, whiten_eps=whiten_eps
                    )
                    self.depth_whiten_U[d_i].copy_(u_d.to(device=device, dtype=torch.float32))
                    self.depth_whiten_scale[d_i].copy_(sc_d.to(device=device, dtype=torch.float32))
                    whiten_active_modes.append(int((sc_d > 1e-4).sum().item()))
            self.post_mean.copy_((sum_post / float(total_toks)).to(device=device, dtype=torch.float32))
            if do_whiten and sum_pp is not None and self.post_whiten_U is not None and self.post_whiten_scale is not None:
                u_p, sc_p = _fit_lowrank_whiten(
                    sum_post, sum_pp, total_toks, self.whiten_rank, whiten_eps=whiten_eps
                )
                self.post_whiten_U.copy_(u_p.to(device=device, dtype=torch.float32))
                self.post_whiten_scale.copy_(sc_p.to(device=device, dtype=torch.float32))
        info: dict[str, Any] = {
            "total_tokens": total_toks,
            "depth_mean_norms": [round(float(self.depth_mean[d_i].norm().item()), 3) for d_i in range(self.n_depths)],
            "post_mean_norm": round(float(self.post_mean.norm().item()), 3),
        }
        if do_whiten:
            info["whiten_rank"] = self.whiten_rank
            info["whiten_active_modes"] = whiten_active_modes
        return info

    def empty_state(self, device: torch.device, *, track_pairs: bool = False) -> TokenBankState:
        slot_pairs = (
            [torch.full((self.num_bank_slots, 2), -1, dtype=torch.long, device=device) for _ in range(self.n_depths)]
            if track_pairs
            else None
        )
        return TokenBankState(
            num_K=[
                torch.zeros((self.num_bank_slots, self.n_heads, self.d_head), dtype=self.board_dtype, device=device)
                for _ in range(self.n_depths)
            ],
            num_V=[
                torch.zeros((self.num_bank_slots, self.d_val), dtype=self.board_dtype, device=device)
                for _ in range(self.n_depths)
            ],
            occ=[
                torch.zeros((self.num_bank_slots,), dtype=torch.float32, device=device)
                for _ in range(self.n_depths)
            ],
            slot_pairs=slot_pairs,
        )

    @torch.no_grad()
    def _capture_passage_chunk(
        self,
        host: nn.Module,
        token_ids_list: list[list[int]],
        *,
        compute_surprisal: bool = True,
        lm_head_chunk: int = 4,
        include_last_raw: bool = True,
    ) -> dict[str, Any]:
        """Single no-grad frozen-Gemma forward pass capturing per-token inputs + valid-only host NLL surprisal."""
        device = self._device()
        pad_id = int(getattr(host.config, "pad_token_id", 0) or 0)
        B = len(token_ids_list)
        lengths = [len(ids) for ids in token_ids_list]
        L_max = max(lengths)
        if L_max < 2:
            raise ValueError("TokenSlotBank requires passages of at least 2 tokens")

        # Build padded input_ids and attention_mask on CPU in one shot -> single H2D transfer
        ids_cpu = torch.full((B, L_max), pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((B, L_max), dtype=torch.long)
        for i, ids in enumerate(token_ids_list):
            L = len(ids)
            ids_cpu[i, :L] = torch.tensor(ids, dtype=torch.long)
            mask_cpu[i, :L] = 1
        ids_pad = ids_cpu.to(device)
        attn_mask = mask_cpu.to(device)

        captured: list[torch.Tensor | None] = [None] * self.n_depths
        captured_next: list[torch.Tensor | None] = [None] * self.n_depths
        handles = []

        def _make_cap(d_i: int):
            def _pre_hook(_mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                captured[d_i] = h[:, :-1].detach().float()
                captured_next[d_i] = h[:, 1:].detach().float()

            return _pre_hook

        for d_i, l_idx in enumerate(self.depths):
            handles.append(host.model.layers[l_idx].register_forward_pre_hook(_make_cap(d_i), with_kwargs=True))

        try:
            last_full = host.model(input_ids=ids_pad, attention_mask=attn_mask, use_cache=False).last_hidden_state
            last_raw = last_full[:, 1:].detach().float()
            last = F.rms_norm(last_raw, (self.d_model,), eps=1e-6)
            frozen_next = host.get_input_embeddings()(ids_pad[:, 1:]).detach().float()

            positions = torch.arange(1, L_max, device=device).unsqueeze(0)
            len_t = torch.tensor(lengths, dtype=torch.long, device=device).unsqueeze(1)
            valid_mask = positions < len_t  # (B, L_max - 1)

            if compute_surprisal:
                # Pack strictly valid (non-pad) tokens into fixed-row chunks on MPS (padded to 448 rows so
                # Apple MPSGraph compiles ONE 262K-vocab kernel shape instead of leaking RAM across shapes,
                # while keeping zero tail-GEMV drift and zero wasted pad compute).
                valid_b, valid_t = torch.nonzero(valid_mask, as_tuple=True)
                n_valid = int(valid_b.numel())
                surprisal = torch.zeros((B, L_max - 1), dtype=torch.float32, device=device)
                if n_valid > 0:
                    flat_h = last_full[valid_b, valid_t]
                    flat_tgt = ids_pad[valid_b, valid_t + 1]
                    fixed_chunk = min(max(lm_head_chunk, 1) * 112, 448)
                    nll_parts = []
                    for s in range(0, n_valid, fixed_chunk):
                        e = min(s + fixed_chunk, n_valid)
                        cur = e - s
                        h_c = flat_h[s:e]
                        tgt_c = flat_tgt[s:e]
                        if device.type == "mps" and cur < fixed_chunk:
                            pad_n = fixed_chunk - cur
                            h_c = F.pad(h_c, (0, 0, 0, pad_n))
                            tgt_c = F.pad(tgt_c, (0, pad_n), value=0)
                        logits_c = host.lm_head(h_c)
                        ce_c = F.cross_entropy(logits_c.float(), tgt_c, reduction="none")
                        nll_parts.append(ce_c[:cur])
                    surprisal[valid_b, valid_t] = torch.cat(nll_parts, dim=0)
            else:
                surprisal = torch.zeros((B, L_max - 1), dtype=torch.float32, device=device)
        finally:
            for h in handles:
                h.remove()

        token_pairs = torch.stack((ids_pad[:, :-1], ids_pad[:, 1:]), dim=-1)  # (B, L_max - 1, 2)
        passage_tags = torch.stack([make_passage_tag(ids, self.d_head) for ids in token_ids_list], dim=0).to(device)
        out: dict[str, Any] = {
            "hidden": [t for t in captured],
            "hidden_next": [t for t in captured_next],
            "last": last,
            "frozen_next": frozen_next,
            "surprisal": surprisal,
            "valid_mask": valid_mask,
            "token_pairs": token_pairs,
            "passage_tags": passage_tags,
        }
        if include_last_raw:
            out["last_raw"] = last_raw
        return out

    @torch.no_grad()
    def capture_passage_tokens(
        self,
        host: nn.Module,
        token_ids_list: list[list[int]],
        *,
        compute_surprisal: bool = True,
        lm_head_chunk: int = 4,
        bucket_size: int = 0,
        include_last_raw: bool = True,
    ) -> dict[str, Any]:
        """Capture per-token inputs + exact host NLL surprisal, with optional length-bucketing."""
        B = len(token_ids_list)
        if bucket_size <= 0 or B <= bucket_size:
            return self._capture_passage_chunk(
                host,
                token_ids_list,
                compute_surprisal=compute_surprisal,
                lm_head_chunk=lm_head_chunk,
                include_last_raw=include_last_raw,
            )

        # Length-bucket into sorted chunks, run frozen Gemma with minimal padding, then unsort back to original order
        order = sorted(range(B), key=lambda i: len(token_ids_list[i]))
        L_global = max(len(ids) for ids in token_ids_list) - 1
        chunks = [
            self._capture_passage_chunk(
                host,
                [token_ids_list[i] for i in order[s : s + bucket_size]],
                compute_surprisal=compute_surprisal,
                lm_head_chunk=lm_head_chunk,
                include_last_raw=include_last_raw,
            )
            for s in range(0, B, bucket_size)
        ]

        def _pad_cat(tensors: list[torch.Tensor], pad_val: float | int = 0) -> torch.Tensor:
            padded = []
            for t in tensors:
                diff = L_global - t.shape[1]
                if diff > 0:
                    pad_spec = [0] * (2 * (t.ndim - 2)) + [0, diff]
                    t = F.pad(t, pad_spec, value=pad_val)
                padded.append(t)
            return torch.cat(padded, dim=0)

        inv_order = [0] * B
        for pos, orig_i in enumerate(order):
            inv_order[orig_i] = pos
        device = self._device()
        inv_t = torch.tensor(inv_order, dtype=torch.long, device=device)

        out: dict[str, Any] = {
            "hidden": [_pad_cat([c["hidden"][d] for c in chunks])[inv_t] for d in range(self.n_depths)],
            "hidden_next": [_pad_cat([c["hidden_next"][d] for c in chunks])[inv_t] for d in range(self.n_depths)],
            "last": _pad_cat([c["last"] for c in chunks])[inv_t],
            "frozen_next": _pad_cat([c["frozen_next"] for c in chunks])[inv_t],
            "surprisal": _pad_cat([c["surprisal"] for c in chunks])[inv_t],
            "valid_mask": _pad_cat([c["valid_mask"] for c in chunks], pad_val=0)[inv_t],
            "token_pairs": _pad_cat([c["token_pairs"] for c in chunks], pad_val=-1)[inv_t],
            "passage_tags": torch.cat([c["passage_tags"] for c in chunks], dim=0)[inv_t],
        }
        if include_last_raw:
            out["last_raw"] = _pad_cat([c["last_raw"] for c in chunks])[inv_t]
        return out

    def project_wave(
        self,
        cap: dict[str, Any],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float]:
        """Project captured passage token states into per-depth (K, V, gate) + mean passage surprise mass."""
        valid_mask = cap["valid_mask"]
        surprisal = cap["surprisal"]
        passage_tags = cap["passage_tags"]
        last_f = cap["last"].float()
        ctx = last_f if self.bidir_ctx is None else self.bidir_ctx(last_f, valid_mask)[0]
        v_norm = F.rms_norm(cap["frozen_next"].float(), (self.d_model,), eps=1e-6)
        v_frozen = v_norm if self.write_val_proj is None else self.write_val_proj(v_norm)
        ks, vs, gs, masses = [], [], [], []
        for d_i in range(self.n_depths):
            w_u = self.depth_whiten_U[d_i] if self.depth_whiten_U is not None else None
            w_s = self.depth_whiten_scale[d_i] if self.depth_whiten_scale is not None else None
            k_w, v_w, g_w, mass = self.depth_banks[d_i].project_tokens(
                cap["hidden"][d_i],
                cap["hidden_next"][d_i],
                ctx,
                passage_tags,
                v_frozen,
                surprisal,
                valid_mask,
                depth_mean=self.depth_mean[d_i],
                whiten_U=w_u,
                whiten_scale=w_s,
            )
            ks.append(k_w)
            vs.append(v_w)
            gs.append(g_w)
            masses.append(float(mass.detach().mean().item()))
        return ks, vs, gs, (sum(masses) / max(len(masses), 1))

    @torch.no_grad()
    def precompute_projected_waves_cache(
        self,
        state_base: TokenBankState,
        proj_waves: list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]],
        *,
        enable_compaction: bool | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Precompute reusable compaction caches per (wave, depth) against `state_base`."""
        use_compact = self.enable_compaction if enable_compaction is None else bool(enable_compaction)
        out: list[list[dict[str, Any]]] = []
        for ks, vs, gs in proj_waves:
            out.append([
                self.depth_banks[d_i].precompute_wave_cache(
                    state_base.num_K[d_i],
                    state_base.num_V[d_i],
                    state_base.occ[d_i],
                    ks[d_i],
                    vs[d_i],
                    gs[d_i],
                    enable_compaction=use_compact,
                )
                for d_i in range(self.n_depths)
            ])
        return out

    def precompute_live_loo_cache(
        self,
        state_pre: TokenBankState,
        ks: list[torch.Tensor],
        vs: list[torch.Tensor],
        gs: list[torch.Tensor],
    ) -> list[dict[str, Any]]:
        """Precompute exact leave-one-out live compaction cache across all depths for one micro-board."""
        return [
            self.depth_banks[d_i].precompute_live_loo_cache(
                state_pre.num_K[d_i],
                state_pre.num_V[d_i],
                state_pre.occ[d_i],
                ks[d_i],
                vs[d_i],
                gs[d_i],
            )
            for d_i in range(self.n_depths)
        ]

    def apply_live_loo_wave(
        self,
        state_pre: TokenBankState,
        loo_caches: list[dict[str, Any]],
        exclude_b: int,
        mean_mass: float = 0.0,
    ) -> tuple[TokenBankState, dict[str, float]]:
        """Apply exact leave-one-out peer compaction excluding `exclude_b`."""
        dK_all, dV_all, dO_all = [], [], []
        evict_masks: list[torch.Tensor | None] = []
        tot_novel, tot_overflow, tot_active, tot_merged = 0.0, 0.0, 0.0, 0.0
        tot_evicted, tot_skipped = 0.0, 0.0
        mean_gates, act_pas = [], []
        for d_i in range(self.n_depths):
            dK, dV, dO, st, ev_m = self.depth_banks[d_i].compute_live_loo_deltas(
                self.seed_K[d_i],
                state_pre.num_K[d_i],
                state_pre.num_V[d_i],
                state_pre.occ[d_i],
                loo_caches[d_i],
                exclude_b,
            )
            dK_all.append(dK)
            dV_all.append(dV)
            dO_all.append(dO)
            evict_masks.append(ev_m)
            mean_gates.append(st["mean_gate"])
            act_pas.append(st["active_per_agent"])
            tot_active += st["n_active"]
            tot_novel += st["n_novel_reps"]
            tot_overflow += st["n_overflow_reps"]
            tot_evicted += st["n_evicted"]
            tot_skipped += st["n_skipped"]
            tot_merged += st["n_merged"]

        state_next = state_pre.add_deltas(dK_all, dV_all, dO_all, evict_masks=evict_masks)
        agg_stats = {
            "mean_gate": sum(mean_gates) / max(len(mean_gates), 1),
            "active_per_agent": sum(act_pas) / max(len(act_pas), 1),
            "mean_mass": mean_mass,
            "n_active": tot_active,
            "n_novel_reps": tot_novel,
            "n_overflow_reps": tot_overflow,
            "n_evicted": tot_evicted,
            "n_skipped": tot_skipped,
            "n_merged": tot_merged,
            "n_false_merges": 0.0,
            "overflow_frac": tot_overflow / max(tot_novel, 1.0),
            "merge_frac": tot_merged / max(tot_active, 1.0),
            "false_merge_frac": 0.0,
        }
        return state_next, agg_stats

    def apply_projected_wave(
        self,
        state_pre: TokenBankState,
        ks: list[torch.Tensor],
        vs: list[torch.Tensor],
        gs: list[torch.Tensor],
        mean_mass: float = 0.0,
        *,
        enable_compaction: bool | None = None,
        compute_stats: bool = True,
        return_per_agent: bool = True,
        token_pairs: torch.Tensor | None = None,
        wave_caches: list[dict[str, Any]] | None = None,
        evict_out: list[torch.Tensor | None] | None = None,
    ) -> tuple[TokenBankState, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
        use_compact = self.enable_compaction if enable_compaction is None else bool(enable_compaction)
        dK_all, dV_all, dO_all = [], [], []
        evict_masks: list[torch.Tensor | None] = []
        next_pairs_all: list[torch.Tensor] | None = [] if state_pre.slot_pairs is not None else None

        tot_novel, tot_overflow, tot_active, tot_merged, tot_false = 0.0, 0.0, 0.0, 0.0, 0.0
        tot_evicted, tot_skipped = 0.0, 0.0
        mean_gates, act_pas = [], []
        for d_i in range(self.n_depths):
            sp_pre = state_pre.slot_pairs[d_i] if state_pre.slot_pairs is not None else None
            dK, dV, dO, st, sp_next = self.depth_banks[d_i].compute_wave_deltas(
                self.seed_K[d_i],
                state_pre.num_K[d_i],
                state_pre.num_V[d_i],
                state_pre.occ[d_i],
                ks[d_i],
                vs[d_i],
                gs[d_i],
                enable_compaction=use_compact,
                token_pairs=token_pairs if sp_pre is not None else None,
                slot_pairs_pre=sp_pre,
                compute_stats=compute_stats,
                return_per_agent=return_per_agent,
                wave_cache=wave_caches[d_i] if wave_caches is not None else None,
                evict_out=evict_masks,
            )
            dK_all.append(dK)
            dV_all.append(dV)
            dO_all.append(dO)
            if next_pairs_all is not None and sp_next is not None:
                next_pairs_all.append(sp_next)
            mean_gates.append(st["mean_gate"])
            act_pas.append(st["active_per_agent"])
            tot_active += st["n_active"]
            tot_novel += st["n_novel_reps"]
            tot_overflow += st["n_overflow_reps"]
            tot_evicted += st["n_evicted"]
            tot_skipped += st["n_skipped"]
            tot_merged += st["n_merged"]
            tot_false += st["n_false_merges"]

        if evict_out is not None:
            for d_i, ev_m in enumerate(evict_masks):
                if ev_m is not None:
                    evict_out[d_i] = ev_m if evict_out[d_i] is None else (evict_out[d_i] | ev_m)

        if return_per_agent:
            state_next = state_pre.add_deltas(
                [t.sum(dim=0) for t in dK_all],
                [t.sum(dim=0) for t in dV_all],
                [t.sum(dim=0) for t in dO_all],
                slot_pairs=next_pairs_all,
                evict_masks=evict_masks,
            )
        else:
            state_next = state_pre.add_deltas(
                dK_all,
                dV_all,
                dO_all,
                slot_pairs=next_pairs_all,
                evict_masks=evict_masks,
            )
        agg_stats = {
            "mean_gate": sum(mean_gates) / max(len(mean_gates), 1),
            "active_per_agent": sum(act_pas) / max(len(act_pas), 1),
            "mean_mass": mean_mass,
            "n_active": tot_active,
            "n_novel_reps": tot_novel,
            "n_overflow_reps": tot_overflow,
            "n_evicted": tot_evicted,
            "n_skipped": tot_skipped,
            "n_merged": tot_merged,
            "n_false_merges": tot_false,
            "overflow_frac": tot_overflow / max(tot_novel, 1.0),
            "merge_frac": tot_merged / max(tot_active, 1.0),
            "false_merge_frac": tot_false / max(tot_merged, 1.0),
        }
        return state_next, dK_all, dV_all, dO_all, agg_stats

    def apply_wave(
        self,
        state_pre: TokenBankState,
        cap: dict[str, Any],
        *,
        enable_compaction: bool | None = None,
        compute_stats: bool = True,
    ) -> tuple[TokenBankState, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
        ks, vs, gs, mean_mass = self.project_wave(cap)
        return self.apply_projected_wave(
            state_pre,
            ks,
            vs,
            gs,
            mean_mass,
            enable_compaction=enable_compaction,
            compute_stats=compute_stats,
            token_pairs=cap.get("token_pairs"),
        )

    def prepare_batched_kv(
        self,
        states: list[TokenBankState],
        *,
        compact_slice: bool = True,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, list[torch.Tensor]]]:
        """Prepare occupied (K, V, occ) across a batch of B independent TokenBankStates."""
        B = len(states)
        device = states[0].occ[0].device
        prepared = []
        if not compact_slice:
            # Fast fully batched path (used when record_probe=False): 3 batched ops instead of 48 sequential calls.
            empty_idx = [torch.empty((0,), dtype=torch.long, device=device) for _ in range(B)]
            for d_i in range(self.n_depths):
                O_b = torch.stack([st.occ[d_i] for st in states], dim=0)  # (B, M)
                if not bool((O_b > 1e-6).any().item()):
                    prepared.append((None, None, None, None, empty_idx))
                    continue
                num_K_b = torch.stack([st.num_K[d_i] for st in states], dim=0).float()  # (B, M, H, D)
                num_V_b = torch.stack([st.num_V[d_i] for st in states], dim=0).float()  # (B, M, d_val)
                occ_safe = O_b.float().clamp_min(1e-6)
                K_avg = num_K_b / occ_safe[:, :, None, None]
                K_content = F.normalize(K_avg[:, :, :3, :], dim=-1, eps=1e-6)
                K_b = torch.cat((K_content, K_avg[:, :, 3:4, :]), dim=2)
                V_b = num_V_b / occ_safe[:, :, None]
                prepared.append((K_b, V_b, O_b.float(), None, empty_idx))
            return prepared

        for d_i in range(self.n_depths):
            bank_d = self.depth_banks[d_i]
            parts = [bank_d.effective_kv_occ(st.num_K[d_i], st.num_V[d_i], st.occ[d_i]) for st in states]
            counts = [p[0].numel() for p in parts]
            n_max = max(counts) if counts else 0
            occ_indices = [p[0] for p in parts]
            if n_max == 0:
                prepared.append((None, None, None, None, occ_indices))
                continue
            if all(c == n_max for c in counts):
                K_b = torch.stack([p[1] for p in parts], dim=0)
                V_b = torch.stack([p[2] for p in parts], dim=0)
                O_b = torch.stack([p[3] for p in parts], dim=0)
                valid_m = None
            else:
                K_b = torch.zeros((B, n_max, self.n_heads, self.d_head), dtype=torch.float32, device=device)
                V_b = torch.zeros((B, n_max, self.d_val), dtype=torch.float32, device=device)
                O_b = torch.zeros((B, n_max), dtype=torch.float32, device=device)
                valid_m = torch.zeros((B, n_max), dtype=torch.bool, device=device)
                for i, p in enumerate(parts):
                    n_i = counts[i]
                    if n_i > 0:
                        K_b[i, :n_i] = p[1]
                        V_b[i, :n_i] = p[2]
                        O_b[i, :n_i] = p[3]
                        valid_m[i, :n_i] = True
            prepared.append((K_b, V_b, O_b, valid_m, occ_indices))
        return prepared

    @contextmanager
    def attach_reader_hooks(
        self,
        host: nn.Module,
        states: list[TokenBankState],
        *,
        record_probe: bool = False,
    ):
        """Attach 4 landing hooks (pre layers `self.depths` and post `host.model.norm`)."""
        prepared = self.prepare_batched_kv(states, compact_slice=record_probe)
        first_landing = self.depth_landings[0]
        probe_out: dict[str, Any] = {
            "null_masses": {name: [] for name in self.landings},
            "last_probs": {name: None for name in self.landings},
            "last_u_hat": {name: None for name in self.landings},
            "occ_indices": {name: prepared[self.landing_to_depth[name]][4] for name in self.landings},
        }
        handles = []
        # Cross-depth & KV-cache-consistent causal tag accumulators (exact single-pass == KV-cached decode parity)
        u_cross_depth: list[torch.Tensor | None] = [None]
        u_layer_hist: dict[str, torch.Tensor | None] = {name: None for name in self.landings}

        def _make_pre_hook(name: str):
            d_i = self.landing_to_depth[name]
            K_b, V_b, O_b, valid_m, _ = prepared[d_i]
            reader = self.readers[name]
            d_mean = self.depth_mean[d_i]
            d_wu = self.depth_whiten_U[d_i] if self.depth_whiten_U is not None else None
            d_ws = self.depth_whiten_scale[d_i] if self.depth_whiten_scale is not None else None
            ent_mod = self.depth_banks[d_i].write_entity_key

            def _pre(_mod, args, kwargs):
                if name == first_landing:
                    u_cross_depth[0] = None
                if K_b is None:
                    return None
                if args:
                    h_new, nm, lp, u_out, u_t_next, lu = reader.read_batched(
                        args[0], K_b, V_b, O_b, valid_m,
                        entity_key_mod=ent_mod,
                        depth_mean=d_mean, whiten_U=d_wu, whiten_scale=d_ws,
                        u_prev_depth=u_cross_depth[0], u_prev_time=u_layer_hist[name],
                        record_probe=record_probe,
                    )
                    u_cross_depth[0] = u_out
                    u_layer_hist[name] = u_t_next
                    if record_probe:
                        if nm is not None:
                            probe_out["null_masses"][name].append(nm)
                            probe_out["last_probs"][name] = lp
                        if lu is not None:
                            probe_out["last_u_hat"][name] = lu
                    return (h_new, *args[1:]), kwargs
                h_new, nm, lp, u_out, u_t_next, lu = reader.read_batched(
                    kwargs["hidden_states"], K_b, V_b, O_b, valid_m,
                    entity_key_mod=ent_mod,
                    depth_mean=d_mean, whiten_U=d_wu, whiten_scale=d_ws,
                    u_prev_depth=u_cross_depth[0], u_prev_time=u_layer_hist[name],
                    record_probe=record_probe,
                )
                u_cross_depth[0] = u_out
                u_layer_hist[name] = u_t_next
                if record_probe:
                    if nm is not None:
                        probe_out["null_masses"][name].append(nm)
                        probe_out["last_probs"][name] = lp
                    if lu is not None:
                        probe_out["last_u_hat"][name] = lu
                return args, {**kwargs, "hidden_states": h_new}

            return _pre

        def _make_post_hook(name: str):
            d_i = self.landing_to_depth[name]
            K_b, V_b, O_b, valid_m, _ = prepared[d_i]
            reader = self.readers[name]
            p_mean = self.post_mean
            p_wu = self.post_whiten_U
            p_ws = self.post_whiten_scale
            ent_mod = self.depth_banks[d_i].write_entity_key

            def _post(_mod, _inp, out):
                if K_b is None:
                    return out
                h_new, nm, lp, u_out, u_t_next, lu = reader.read_batched(
                    out, K_b, V_b, O_b, valid_m,
                    entity_key_mod=ent_mod,
                    depth_mean=p_mean, whiten_U=p_wu, whiten_scale=p_ws,
                    u_prev_depth=u_cross_depth[0], u_prev_time=u_layer_hist[name],
                    record_probe=record_probe,
                )
                u_cross_depth[0] = u_out
                u_layer_hist[name] = u_t_next
                if record_probe:
                    if nm is not None:
                        probe_out["null_masses"][name].append(nm)
                        probe_out["last_probs"][name] = lp
                    if lu is not None:
                        probe_out["last_u_hat"][name] = lu
                return h_new

            return _post

        for l_idx, name in zip(self.depths, self.depth_landings, strict=True):
            handles.append(host.model.layers[l_idx].register_forward_pre_hook(_make_pre_hook(name), with_kwargs=True))
        handles.append(host.model.norm.register_forward_hook(_make_post_hook("post")))

        try:
            yield probe_out
        finally:
            for h in handles:
                h.remove()

    def batch_answer_loss(
        self,
        host: nn.Module,
        req_inps: list[torch.Tensor],
        req_tgts: list[torch.Tensor],
        req_pos: list[torch.Tensor],
        states: list[TokenBankState],
        *,
        reduction: str = "example_mean",
    ) -> tuple[torch.Tensor, float, float]:
        """Compute pure answer next-token CE, plus separate Token-0 CE and Token-1+ CE diagnostics."""
        device = self._device()
        pad_id = int(getattr(host.config, "pad_token_id", 0) or 0)
        B = len(req_inps)
        lengths = [int(x.numel()) for x in req_inps]
        L_max = max(lengths)
        ids_cpu = torch.full((B, L_max), pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((B, L_max), dtype=torch.long)
        for i, x in enumerate(req_inps):
            L = int(x.numel())
            ids_cpu[i, :L] = x
            mask_cpu[i, :L] = 1
        ids = ids_cpu.to(device)
        attn_mask = mask_cpu.to(device)

        with self.attach_reader_hooks(host, states, record_probe=False):
            logits = host(input_ids=ids, attention_mask=attn_mask, use_cache=False).logits

        # Single batched gather + 262K-vocab CE across all B answer spans (1 H2D + 1 CE + 1 CPU sync)
        ans_lens = [int(p.numel()) for p in req_pos]
        flat_b = torch.cat([torch.full((L_a,), i, dtype=torch.long) for i, L_a in enumerate(ans_lens)], dim=0).to(device)
        flat_p = torch.cat(req_pos, dim=0).to(device)
        flat_t = torch.cat(req_tgts, dim=0).to(device)
        ans_logits = logits[flat_b, flat_p].float()
        n_ans = int(flat_t.numel())
        if device.type == "mps" and n_ans > 0:
            # Bucket 262K-vocab answer CE to multiples of 64 rows so MPSGraph caches only 1-2 shapes
            pad_to = ((n_ans + 63) // 64) * 64
            if pad_to > n_ans:
                pad_n = pad_to - n_ans
                ans_logits = F.pad(ans_logits, (0, 0, 0, pad_n))
                flat_t_ce = F.pad(flat_t, (0, pad_n), value=0)
            else:
                flat_t_ce = flat_t
            flat_ce = F.cross_entropy(ans_logits, flat_t_ce, reduction="none")[:n_ans]
        else:
            flat_ce = F.cross_entropy(ans_logits, flat_t, reduction="none")

        losses = []
        t0_vals: list[float] = []
        trest_vals: list[float] = []
        flat_ce_cpu = flat_ce.detach().cpu().tolist()
        off = 0
        for L_a in ans_lens:
            seg = flat_ce[off : off + L_a]
            losses.append(seg.mean())
            t0_vals.append(float(flat_ce_cpu[off]))
            if L_a > 1:
                trest_vals.append(sum(flat_ce_cpu[off + 1 : off + L_a]) / float(L_a - 1))
            off += L_a
        mean_t0 = sum(t0_vals) / max(len(t0_vals), 1)
        mean_tr = sum(trest_vals) / max(len(trest_vals), 1)
        if reduction == "token_mean":
            loss_out = flat_ce.mean()
        elif reduction == "example_mean":
            loss_out = torch.stack(losses).mean()
        else:
            raise ValueError(f"Unsupported reduction: {reduction!r}")
        return loss_out, mean_t0, mean_tr

    @torch.no_grad()
    def greedy_decode(
        self,
        host: nn.Module,
        tokenizer,
        prompt_ids: list[int],
        state: TokenBankState,
        *,
        output_limit: int = 16,
        record_probe: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Greedy KV-cached decode through frozen Gemma-3 with token-slot reader hooks."""
        device = self._device()
        eos_id = tokenizer.eos_token_id
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen: list[int] = []
        with self.attach_reader_hooks(host, [state], record_probe=record_probe) as probe:
            out = host(input_ids=inp, use_cache=True)
            past_kv = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            for _ in range(output_limit):
                if eos_id is not None and nxt == int(eos_id):
                    break
                gen.append(nxt)
                t_in = torch.tensor([[nxt]], dtype=torch.long, device=device)
                out = host(input_ids=t_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
        return tokenizer.decode(gen, skip_special_tokens=True).strip(), probe

    @torch.no_grad()
    def diagnostics(self, state: TokenBankState) -> dict[str, Any]:
        """Compute occupied slot counts, effective slots, and occupied-key singular values per depth."""
        depths_info = []
        for d_i in range(self.n_depths):
            occ = state.occ[d_i].detach().float()
            occ_mask = occ > 1e-8
            n_occ = int(occ_mask.sum().item())
            d_content = 3 * self.d_head
            if n_occ == 0:
                depths_info.append({
                    "depth": d_i,
                    "host_layer": self.depths[d_i],
                    "D": d_content,
                    "n_occupied": 0,
                    "eff_slots": 0.0,
                    "eff_rank_k": 0.0,
                    "sv_G": [0.0] * d_content,
                })
                continue
            p = occ[occ_mask] / occ[occ_mask].sum().clamp_min(1e-12)
            eff_slots = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
            _, K_occ, _, occ_o = self.depth_banks[d_i].effective_kv_occ(
                state.num_K[d_i].detach(), state.num_V[d_i].detach(), occ
            )
            # Measure effective rank strictly on the 3 learned content heads (Heads 0..2, 192d)
            # so random orthogonal Head-3 passage tags never artificially inflate rank.
            d_content = 3 * self.d_head
            K_flat = F.normalize(K_occ[:, :3, :].reshape(n_occ, d_content), dim=-1, eps=1e-6)
            w_sqrt = occ_o.cpu().double().sqrt().unsqueeze(-1)
            sv = torch.linalg.svdvals(w_sqrt * K_flat.cpu().double())
            if sv.numel() < d_content:
                sv = F.pad(sv, (0, d_content - sv.numel()))
            sv_list = sv[:d_content].tolist()
            p_sv = sv.square()
            p_sv = p_sv / p_sv.sum().clamp_min(1e-12)
            eff_rank_k = float(torch.exp(-(p_sv * p_sv.clamp_min(1e-12).log()).sum()).item())
            depths_info.append({
                "depth": d_i,
                "host_layer": self.depths[d_i],
                "D": d_content,
                "n_occupied": n_occ,
                "eff_slots": round(eff_slots, 2),
                "eff_rank_k": round(eff_rank_k, 2),
                "sv_G": sv_list,
            })
        return {"depths": depths_info, "board_bytes": state.nbytes()}


if __name__ == "__main__":
    bank = TokenSlotBank()
    st = bank.empty_state(torch.device("cpu"))
    n_p = sum(p.numel() for p in bank.parameters() if p.requires_grad)
    print(
        f"OK: board={st.nbytes()/(1024*1024):.2f} MiB "
        f"(M={bank.num_bank_slots}, d_val={bank.d_val}, dtype={bank.board_dtype_name}, "
        f"val_mode={bank.value_mode}, r={bank.val_rank}, bidir={bank.use_bidir_ctx}, "
        f"wf_win={bank.waterfill_window}, ov={bank.overflow_mode}, "
        f"tag_reset={bank.use_tag_reset}, r0_hop1={bank.r0_hop1}, r0_freeze={bank.r0_freeze_read}, "
        f"depths={bank.depths}), trainable_params={n_p:,}"
    )
