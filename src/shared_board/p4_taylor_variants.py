"""Architectural variants of TaylorPrimalP4Runner (clean subclass, zero edits to pinned P4 files).

Implements composable, opt-in variants on top of the 2nd-order Block-Taylor primal board:
  #1  kernel_mode="multipole"     — Suppressed-carrier centered multipole kernel K(c)=(16c^2+16c-1)/31 (D=2432).
      kernel_mode="bilinear_and"  — Zero-mean bilinear AND-kernel [alpha*a0, beta*(a1 x a2)] (D=2464).
  #2  fixed_ridge=<float>         — Peer-count-invariant gate-matched ridge lambda_0 (replaces 1e-4*tr(G)/256).
  #3  squelch_mode="hit_vrms"     — Exact primal-dual subspace hit p(q) in [0,1] from Cholesky factor +
                                    peer-invariant O(1) write-value RMS v_bar + soft-floored injection.
  #4  null_anchor_gate=True       — Decoupled content gate c_t scaling H_d while G_d keeps full g_t;
      self_whiten=True            — Optional requester self-whitening (adds own writes with values=0 to G_d).
"""

import math
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from shared_board.keep_intermediates import projection_contexts
from shared_board.p4_realistic_capacity import (
    CausalWrites,
    Delivery,
    LeadingCholesky,
    ReadChunk,
    host_tensor,
    merge_writes,
    prefix_ends,
    recompute,
    solve_chunks,
)
from shared_board.p4_realistic_runner import DEPTHS, LANDINGS, PerThread, Projection, VALUE_WIDTH
from shared_board.p4_taylor_primal import (
    TAYLOR_GROUPS,
    TAYLOR_TAU,
    TaylorPrimalP4Runner,
    _triu_indices,
    taylor_features,
    taylor_gram_and_kernel,
    taylor_kernel,
)
from shared_board.ridge_primitives import KEYS, RIDGE, SOLVE_BYTES, DualBoard, safe_sqrt
from torch.utils.checkpoint import checkpoint

# ---------------------------------------------------------------------------
# Feature maps & exact analytic kernels (#1 multipole, #1b bilinear_and)
# ---------------------------------------------------------------------------

BILINEAR_LIN_DIM = 160
BILINEAR_FAC_DIM = 48  # 160 + 48 + 48 = 256 == KEYS; D = 160 + 48*48 = 2464
BILINEAR_ALPHA = 0.5
BILINEAR_BETA = math.sqrt(1.0 - BILINEAR_ALPHA * BILINEAR_ALPHA)


def variant_feature_width(kernel_mode: str, *, groups: int = TAYLOR_GROUPS) -> int:
    head_dim = KEYS // groups
    if kernel_mode == "taylor":
        return 1 + groups * (head_dim + head_dim * (head_dim + 1) // 2)  # 2433
    if kernel_mode == "multipole":
        return groups * (head_dim + head_dim * (head_dim + 1) // 2)  # 2432
    if kernel_mode == "multipole_q15":
        return groups * (head_dim + (head_dim - 1) + head_dim * (head_dim - 1) // 2)  # 2416
    if kernel_mode == "bilinear_and":
        return BILINEAR_LIN_DIM + BILINEAR_FAC_DIM * BILINEAR_FAC_DIM  # 2464
    raise ValueError(f"unknown kernel_mode: {kernel_mode}")


def _unit_heads(address: torch.Tensor, *, groups: int = TAYLOR_GROUPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Split (..., KEYS) into (..., G, d') unit-norm heads; zero vectors stay zero with r_g = ||u_g||^2."""
    head_dim = address.shape[-1] // groups
    if head_dim * groups != address.shape[-1]:
        raise ValueError(f"address width {address.shape[-1]} is not divisible by groups={groups}")
    u = address.reshape(*address.shape[:-1], groups, head_dim)
    u_hat = F.normalize(u, dim=-1, eps=1e-6)
    r = u_hat.square().sum(dim=-1, keepdim=True)  # 1.0 for nonzero head, 0.0 for exact-zero padding
    return u_hat, r


def multipole_features(address: torch.Tensor, *, groups: int = TAYLOR_GROUPS) -> torch.Tensor:
    """Zero-mean, antipodal-rebound-free centered multipole map phi: R^256 -> R^2432.

    For unit heads u_g in S^{d'-1} with c_g = u_g(q)^T u_g(k):
        phi(q)^T phi(k) = (1/G) sum_g (d' c_g^2 + d' c_g - r_q r_k) / (2 d' - 1).
    At d'=16: K(c) = (16 c^2 + 16 c - 1) / 31 -> ||phi||=1, E[K]=0, K(1)=1, K(0)=K(-1)=-1/31.
    """
    u_hat, r = _unit_heads(address, groups=groups)
    head_dim = u_hat.shape[-1]
    idx_i, idx_j = _triu_indices(head_dim, u_hat.device)
    diag = u_hat * u_hat - r / float(head_dim)
    off = (u_hat[..., idx_i] * u_hat[..., idx_j]) * math.sqrt(2.0)
    scale = math.sqrt(head_dim / ((2 * head_dim - 1) * groups))
    return torch.cat((u_hat, diag, off), dim=-1).reshape(*address.shape[:-1], -1) * scale


def multipole_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
) -> torch.Tensor:
    """Exact FP64 inner product multipole_features(q) @ multipole_features(k)^T."""
    uq, rq = _unit_heads(query_addr.double(), groups=groups)
    uk, rk = _unit_heads(key_addr.double(), groups=groups)
    head_dim = uq.shape[-1]
    uq = uq.transpose(-3, -2)  # (..., G, Q, d')
    uk = uk.transpose(-3, -2)  # (..., G, K, d')
    rq = rq.transpose(-3, -2)  # (..., G, Q, 1)
    rk = rk.transpose(-3, -2)  # (..., G, K, 1)
    c = uq @ uk.mT
    poly = (head_dim * (c.square() + c) - rq @ rk.mT) / float(2 * head_dim - 1)
    return poly.mean(dim=-3)


def multipole_gram_and_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    need_gram: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    uq, rq = _unit_heads(query_addr.double(), groups=groups)
    uk, rk = _unit_heads(key_addr.double(), groups=groups)
    head_dim = uq.shape[-1]
    denom = float(2 * head_dim - 1)
    uq, uk = uq.transpose(-3, -2), uk.transpose(-3, -2)
    rq, rk = rq.transpose(-3, -2), rk.transpose(-3, -2)
    qc = uq @ uk.mT
    kernel = ((head_dim * (qc.square() + qc) - rq @ rk.mT) / denom).mean(dim=-3)
    if not need_gram:
        return None, kernel
    kc = uk @ uk.mT
    gram = ((head_dim * (kc.square() + kc) - rk @ rk.mT) / denom).mean(dim=-3)
    return gram, kernel


_Q15_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _q15_basis(head_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fixed (d', d'-1) orthonormal Helmert contrast spanning {x : 1^T x = 0}."""
    key = (head_dim, device, dtype)
    cached = _Q15_CACHE.get(key)
    if cached is not None:
        return cached
    q = torch.zeros((head_dim, head_dim - 1), dtype=torch.float64)
    for k in range(1, head_dim):
        inv = 1.0 / math.sqrt(float(k * (k + 1)))
        q[:k, k - 1] = inv
        q[k, k - 1] = -float(k) * inv
    q = q.to(device=device, dtype=dtype)
    _Q15_CACHE[key] = q
    return q


def multipole_q15_lin_dim(*, groups: int = TAYLOR_GROUPS) -> int:
    return KEYS  # G * d' == 256


def multipole_q15_features(address: torch.Tensor, *, groups: int = TAYLOR_GROUPS) -> torch.Tensor:
    """Full-rank centered multipole feature map phi: R^256 -> R^2416 (zero null dimensions).

    Projects each head's zero-sum `diag = u^2 - r/d'` onto the fixed orthonormal Helmert contrast
    `Q_15` (d' -> d'-1) and orders output as two contiguous order blocks:
      - [:256]   linear dipole block (G * d')
      - [256:]   quadratic quadrupole block (G * ((d'-1) + d'*(d'-1)//2) = 2160)
    Inner product matches `multipole_features` identically (`< 1e-14` in FP64) with zero null dims.
    """
    u_hat, r = _unit_heads(address, groups=groups)
    head_dim = u_hat.shape[-1]
    idx_i, idx_j = _triu_indices(head_dim, u_hat.device)
    q_basis = _q15_basis(head_dim, u_hat.device, u_hat.dtype)
    diag = u_hat * u_hat - r / float(head_dim)
    diag_q = diag @ q_basis  # (..., G, d'-1)
    off = (u_hat[..., idx_i] * u_hat[..., idx_j]) * math.sqrt(2.0)
    scale = math.sqrt(head_dim / ((2 * head_dim - 1) * groups))
    prefix = address.shape[:-1]
    lin = u_hat.reshape(*prefix, -1) * scale
    quad = torch.cat((diag_q, off), dim=-1).reshape(*prefix, -1) * scale
    return torch.cat((lin, quad), dim=-1)


def multipole_split_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 linear and quadratic order kernels summing to `multipole_kernel`."""
    uq, rq = _unit_heads(query_addr.double(), groups=groups)
    uk, rk = _unit_heads(key_addr.double(), groups=groups)
    head_dim = uq.shape[-1]
    denom = float(2 * head_dim - 1)
    uq, uk = uq.transpose(-3, -2), uk.transpose(-3, -2)
    rq, rk = rq.transpose(-3, -2), rk.transpose(-3, -2)
    c = uq @ uk.mT
    k_lin = ((head_dim * c) / denom).mean(dim=-3)
    k_quad = ((head_dim * c.square() - rq @ rk.mT) / denom).mean(dim=-3)
    return k_lin, k_quad


def multipole_split_gram_and_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    need_gram: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Exact FP64 split (G_lin, G_quad, K_lin, K_quad) for per-order banded ridge solves."""
    uq, rq = _unit_heads(query_addr.double(), groups=groups)
    uk, rk = _unit_heads(key_addr.double(), groups=groups)
    head_dim = uq.shape[-1]
    denom = float(2 * head_dim - 1)
    uq, uk = uq.transpose(-3, -2), uk.transpose(-3, -2)
    rq, rk = rq.transpose(-3, -2), rk.transpose(-3, -2)
    qc = uq @ uk.mT
    k_lin = ((head_dim * qc) / denom).mean(dim=-3)
    k_quad = ((head_dim * qc.square() - rq @ rk.mT) / denom).mean(dim=-3)
    if not need_gram:
        return None, None, k_lin, k_quad
    kc = uk @ uk.mT
    g_lin = ((head_dim * kc) / denom).mean(dim=-3)
    g_quad = ((head_dim * kc.square() - rk @ rk.mT) / denom).mean(dim=-3)
    return g_lin, g_quad, k_lin, k_quad


def bilinear_and_features(address: torch.Tensor) -> torch.Tensor:
    """Zero-mean multiplicative conjunction feature map phi: R^256 -> R^2464."""
    a0, a1, a2 = address.split((BILINEAR_LIN_DIM, BILINEAR_FAC_DIM, BILINEAR_FAC_DIM), dim=-1)
    u0 = F.normalize(a0, dim=-1, eps=1e-6) * BILINEAR_ALPHA
    u1 = F.normalize(a1, dim=-1, eps=1e-6)
    u2 = F.normalize(a2, dim=-1, eps=1e-6)
    prod = (u1[..., :, None] * u2[..., None, :]).flatten(-2) * BILINEAR_BETA
    return torch.cat((u0, prod), dim=-1)


def bilinear_and_kernel(query_addr: torch.Tensor, key_addr: torch.Tensor) -> torch.Tensor:
    q0, q1, q2 = (F.normalize(p, dim=-1, eps=1e-6)
                  for p in query_addr.double().split((BILINEAR_LIN_DIM, BILINEAR_FAC_DIM, BILINEAR_FAC_DIM), dim=-1))
    k0, k1, k2 = (F.normalize(p, dim=-1, eps=1e-6)
                  for p in key_addr.double().split((BILINEAR_LIN_DIM, BILINEAR_FAC_DIM, BILINEAR_FAC_DIM), dim=-1))
    return (BILINEAR_ALPHA ** 2) * (q0 @ k0.mT) + (BILINEAR_BETA ** 2) * ((q1 @ k1.mT) * (q2 @ k2.mT))


def bilinear_and_gram_and_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    need_gram: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    q0, q1, q2 = (F.normalize(p, dim=-1, eps=1e-6)
                  for p in query_addr.double().split((BILINEAR_LIN_DIM, BILINEAR_FAC_DIM, BILINEAR_FAC_DIM), dim=-1))
    k0, k1, k2 = (F.normalize(p, dim=-1, eps=1e-6)
                  for p in key_addr.double().split((BILINEAR_LIN_DIM, BILINEAR_FAC_DIM, BILINEAR_FAC_DIM), dim=-1))
    a2, b2 = BILINEAR_ALPHA ** 2, BILINEAR_BETA ** 2
    kernel = a2 * (q0 @ k0.mT) + b2 * ((q1 @ k1.mT) * (q2 @ k2.mT))
    if not need_gram:
        return None, kernel
    gram = a2 * (k0 @ k0.mT) + b2 * ((k1 @ k1.mT) * (k2 @ k2.mT))
    return gram, kernel


def dispatch_features(address: torch.Tensor, *, kernel_mode: str, groups: int = TAYLOR_GROUPS, tau: float = TAYLOR_TAU):
    if kernel_mode == "taylor":
        return taylor_features(address, groups=groups, tau=tau)
    if kernel_mode == "multipole":
        return multipole_features(address, groups=groups)
    if kernel_mode == "multipole_q15":
        return multipole_q15_features(address, groups=groups)
    if kernel_mode == "bilinear_and":
        return bilinear_and_features(address)
    raise ValueError(f"unknown kernel_mode: {kernel_mode}")


def dispatch_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    kernel_mode: str,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
) -> torch.Tensor:
    if kernel_mode == "taylor":
        return taylor_kernel(query_addr, key_addr, groups=groups, tau=tau)
    if kernel_mode in ("multipole", "multipole_q15"):
        return multipole_kernel(query_addr, key_addr, groups=groups)
    if kernel_mode == "bilinear_and":
        return bilinear_and_kernel(query_addr, key_addr)
    raise ValueError(f"unknown kernel_mode: {kernel_mode}")


def dispatch_gram_and_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    kernel_mode: str,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    need_gram: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    if kernel_mode == "taylor":
        return taylor_gram_and_kernel(query_addr, key_addr, groups=groups, tau=tau, need_gram=need_gram)
    if kernel_mode in ("multipole", "multipole_q15"):
        return multipole_gram_and_kernel(query_addr, key_addr, groups=groups, need_gram=need_gram)
    if kernel_mode == "bilinear_and":
        return bilinear_and_gram_and_kernel(query_addr, key_addr, need_gram=need_gram)
    raise ValueError(f"unknown kernel_mode: {kernel_mode}")


# ---------------------------------------------------------------------------
# Primal & dual FP64 Cholesky solvers supporting fixed_ridge + hit + v_rms
# ---------------------------------------------------------------------------


def variant_primal_moments(
    addresses: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    *,
    kernel_mode: str = "multipole",
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    chunk_size: int = 128,
    return_e2: bool = False,
    return_e_diag: bool = False,
):
    """Order-free additive O(1) primal board accumulation returning (G, H, mass, v_energy[, v_energy2][, e_diag])."""
    width = variant_feature_width(kernel_mode, groups=groups)
    gram = addresses.new_zeros((width, width), dtype=torch.float64)
    moment = addresses.new_zeros((width, values.shape[-1]), dtype=torch.float64)
    mass = addresses.new_zeros((), dtype=torch.float64)
    v_energy = addresses.new_zeros((), dtype=torch.float64)
    v_energy2 = addresses.new_zeros((), dtype=torch.float64) if return_e2 else None
    e_diag = addresses.new_zeros((values.shape[-1],), dtype=torch.float64) if return_e_diag else None
    total = addresses.shape[0]
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        phi = dispatch_features(addresses[start:stop].double(), kernel_mode=kernel_mode, groups=groups, tau=tau)
        g = gates[start:stop].double()
        v = values[start:stop].double()
        weighted = phi.mT * g
        gram = gram + weighted @ phi
        moment = moment + weighted @ v
        mass = mass + g.sum()
        e_i = v.square().mean(dim=-1)
        v_energy = v_energy + (g * e_i).sum()
        if return_e2:
            v_energy2 = v_energy2 + (g * e_i.square()).sum()
        if return_e_diag:
            e_diag = e_diag + (g[:, None] * v.square()).sum(dim=0)
    out = [gram, moment, mass, v_energy]
    if return_e2:
        out.append(v_energy2)
    if return_e_diag:
        out.append(e_diag)
    return tuple(out)


def variant_primal_solve(
    gram: torch.Tensor,
    moment: torch.Tensor,
    mass: torch.Tensor,
    v_energy: torch.Tensor,
    *,
    v_energy2: torch.Tensor | None = None,
    e_diag: torch.Tensor | None = None,
    fixed_ridge: float | None = None,
    banded_frob_ridge: tuple[float, float] | None = None,
    lin_dim: int = KEYS,
    ridge_width: int = KEYS,
    ridge_floor: float = 1e-12,
):
    """Solve (G + Lambda) W = H in FP64 via Cholesky; return (table, norm, factor, ridge, v_rms[, wiener_snr])."""
    system = gram.clone()
    if banded_frob_ridge is not None:
        a_lin, a_quad = float(banded_frob_ridge[0]), float(banded_frob_ridge[1])
        quad_dim = gram.shape[-1] - lin_dim
        frob_lin = gram[..., :lin_dim, :lin_dim].norm(dim=(-2, -1)) / math.sqrt(float(lin_dim))
        frob_quad = gram[..., lin_dim:, lin_dim:].norm(dim=(-2, -1)) / math.sqrt(float(quad_dim))
        lam_lin = (a_lin * frob_lin).clamp_min(ridge_floor)
        lam_quad = (a_quad * frob_quad).clamp_min(ridge_floor)
        ridge = gram.new_empty((*gram.shape[:-2], gram.shape[-1]), dtype=torch.float64)
        ridge[..., :lin_dim] = lam_lin[..., None]
        ridge[..., lin_dim:] = lam_quad[..., None]
        system.diagonal(dim1=-2, dim2=-1).add_(ridge)
    else:
        if fixed_ridge is not None:
            ridge = gram.new_full(gram.shape[:-2], float(fixed_ridge), dtype=torch.float64)
        else:
            diag_sum = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
            ridge = RIDGE * (diag_sum / ridge_width).clamp_min(ridge_floor)
        system.diagonal(dim1=-2, dim2=-1).add_(ridge[..., None])
    factor, _ = torch.linalg.cholesky_ex(system, check_errors=False)
    half = torch.linalg.solve_triangular(factor, moment, upper=False)
    table = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    norm = safe_sqrt(table.square().sum((-2, -1)))
    if v_energy2 is not None:
        v_rms = safe_sqrt(v_energy2 / v_energy.clamp_min(1e-12))
    else:
        v_rms = safe_sqrt(v_energy / mass.clamp_min(1e-12))
    if e_diag is not None:
        fit_diag = (moment * table).sum(dim=-2)
        wiener_snr = (fit_diag / e_diag.clamp_min(1e-12)).clamp(0.0, 1.0)
        return table, norm, factor, ridge, v_rms, wiener_snr
    return table, norm, factor, ridge, v_rms


def variant_dual_solve_chunk_banded(
    g_lin: torch.Tensor,
    g_quad: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    ends: torch.Tensor,
    count: int,
    *,
    banded_frob_ridge: tuple[float, float],
    groups: int = TAYLOR_GROUPS,
    ridge_floor: float = 1e-12,
    need_factor: bool = False,
    need_wiener: bool = False,
    content_weighted_vrms: bool = False,
):
    """Exact differentiable FP64 dual Cholesky solve matching Q15 per-order RMS-Frobenius banded ridge."""
    a_lin, a_quad = float(banded_frob_ridge[0]), float(banded_frob_ridge[1])
    lin_dim = KEYS
    quad_dim = variant_feature_width("multipole_q15", groups=groups) - lin_dim
    gl = g_lin[..., :count, :count]
    gq = g_quad[..., :count, :count]
    gates = gates[..., :count]
    values = values[..., :count, :]
    ends_2d = ends[:, None] if ends.ndim == 1 else ends
    seen = (torch.arange(count, device=gl.device) < ends_2d[..., None]).to(gl.dtype)
    gate = gates * seen
    root = gates.clamp_min(1e-300).sqrt() * seen
    mask = seen[..., :, None] * seen[..., None, :]
    gl_vis = gl * mask
    gq_vis = gq * mask
    frob_l = (root[..., :, None] * gl_vis * root[..., None, :]).norm(dim=(-2, -1)) / math.sqrt(float(lin_dim))
    frob_q = (root[..., :, None] * gq_vis * root[..., None, :]).norm(dim=(-2, -1)) / math.sqrt(float(quad_dim))
    lam_l = (a_lin * frob_l).clamp_min(ridge_floor)
    lam_q = (a_quad * frob_q).clamp_min(ridge_floor)
    ratio = lam_q / lam_l
    keff = ratio[..., None, None] * gl_vis + gq_vis
    eye = torch.eye(count, dtype=gl.dtype, device=gl.device)
    spd_sys = root[..., :, None] * keff * root[..., None, :] + lam_q[..., None, None] * eye
    factor, _ = torch.linalg.cholesky_ex(spd_sys, check_errors=False)
    rhs = values * seen[..., None]
    half = torch.linalg.solve_triangular(factor, root[..., None] * rhs, upper=False)
    w = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    coef = root[..., None] * w
    product = keff @ coef
    norm = safe_sqrt((coef * product).sum((-2, -1)))
    mass = gate.sum(-1)
    e_i = values.square().mean(-1)
    v_energy = (gate * e_i).sum(-1)
    if content_weighted_vrms:
        v_rms = safe_sqrt((gate * e_i.square()).sum(-1) / v_energy.clamp_min(1e-12))
    else:
        v_rms = safe_sqrt(v_energy / mass.clamp_min(1e-12))
    wiener_snr = None
    if need_wiener:
        e_diag = (gate[..., None] * values.square()).sum(dim=-2)
        fit_diag = (gate[..., None] * values * product).sum(dim=-2)
        wiener_snr = (fit_diag / e_diag.clamp_min(1e-12)).clamp(0.0, 1.0)
    return (
        coef,
        norm,
        v_rms,
        factor if need_factor else None,
        root if need_factor else None,
        ratio,
        wiener_snr,
    )


def variant_dual_solve_chunk(
    kernel: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    ends: torch.Tensor,
    count: int,
    *,
    fixed_ridge: float | None = None,
    ridge_width: int = KEYS,
    ridge_floor: float = 1e-12,
    need_factor: bool = False,
    content_weighted_vrms: bool = False,
):
    """Differentiable FP64 SPD Cholesky dual solve (cuSOLVER + cuBLAS, zero host syncs).

    Returns (coef, norm, v_rms, factor, root) where factor/root are None unless need_factor=True.
    """
    if fixed_ridge is None and not need_factor:
        coef, norm = LeadingCholesky.apply(kernel, gates, values, ends, count, ridge_width, ridge_floor)
        ends_2d = ends[:, None] if ends.ndim == 1 else ends
        seen = (torch.arange(count, device=kernel.device) < ends_2d[..., None]).to(kernel.dtype)
        gate = gates[..., :count] * seen
        e_i = values[..., :count, :].square().mean(-1)
        v_energy = (gate * e_i).sum(-1)
        if content_weighted_vrms:
            v_rms = safe_sqrt((gate * e_i.square()).sum(-1) / v_energy.clamp_min(1e-12))
        else:
            v_rms = safe_sqrt(v_energy / gate.sum(-1).clamp_min(1e-12))
        return coef, norm, v_rms, None, None
    kernel = kernel[..., :count, :count]
    gates = gates[..., :count]
    values = values[..., :count, :]
    squares = kernel.diagonal(dim1=-2, dim2=-1)
    ends_2d = ends[:, None] if ends.ndim == 1 else ends
    seen = (torch.arange(count, device=kernel.device) < ends_2d[..., None]).to(kernel.dtype)
    gate = gates * seen
    root = gates.clamp_min(1e-300).sqrt() * seen
    if fixed_ridge is not None:
        ridge = kernel.new_full(gate.shape[:-1], float(fixed_ridge), dtype=kernel.dtype)
    else:
        pre = (gate * squares).sum(-1) / ridge_width
        ridge = RIDGE * pre.clamp_min(ridge_floor)
    mask = seen[..., :, None] * seen[..., None, :]
    visible = kernel * mask
    eye = torch.eye(count, dtype=kernel.dtype, device=kernel.device)
    spd_sys = root[..., :, None] * visible * root[..., None, :] + ridge[..., None, None] * eye
    factor, _ = torch.linalg.cholesky_ex(spd_sys, check_errors=False)
    rhs = values * seen[..., None]
    half = torch.linalg.solve_triangular(factor, root[..., None] * rhs, upper=False)
    w = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    coef = root[..., None] * w
    product = visible @ coef
    square = (coef * product).sum((-2, -1))
    norm = safe_sqrt(square)
    mass = gate.sum(-1)
    e_i = values.square().mean(-1)
    v_energy = (gate * e_i).sum(-1)
    if content_weighted_vrms:
        v_rms = safe_sqrt((gate * e_i.square()).sum(-1) / v_energy.clamp_min(1e-12))
    else:
        v_rms = safe_sqrt(v_energy / mass.clamp_min(1e-12))
    if need_factor:
        return coef, norm, v_rms, factor, root
    return coef, norm, v_rms, None, None


# ---------------------------------------------------------------------------
# Board / delivery wrappers for training and eval (dual + exact O(1) primal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantDualBoard(DualBoard):
    """DualBoard extended with kernel_mode, optional v_rms, Cholesky factors for hit p(q), banded ratios & Wiener SNR."""

    kernel_mode: str = "multipole"
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    v_rms: torch.Tensor | None = None
    factors: torch.Tensor | None = None  # (N_prefix, D_depths, W, W)
    roots: torch.Tensor | None = None    # (N_prefix, D_depths, W)
    ratios: torch.Tensor | None = None   # (N_prefix, D_depths) for banded Frobenius ridge
    wiener_snr: torch.Tensor | None = None  # (N_prefix, D_depths, vw)

    @classmethod
    def join_variant(cls, boards: list["VariantDualBoard"]) -> "VariantDualBoard":
        base = DualBoard.join(boards)
        width = base.coef.shape[-2]
        v_rms = None
        if boards[0].v_rms is not None:
            zero_v = boards[0].v_rms.new_zeros((1, *boards[0].v_rms.shape[1:]))
            v_rms = torch.cat([zero_v, *(b.v_rms for b in boards)])
        ratios = None
        if boards[0].ratios is not None:
            one_r = boards[0].ratios.new_ones((1, *boards[0].ratios.shape[1:]))
            ratios = torch.cat([one_r, *(b.ratios for b in boards)])
        wiener_snr = None
        if boards[0].wiener_snr is not None:
            zero_w = boards[0].wiener_snr.new_zeros((1, *boards[0].wiener_snr.shape[1:]))
            wiener_snr = torch.cat([zero_w, *(b.wiener_snr for b in boards)])
        factors = roots = None
        if boards[0].factors is not None:
            # Pad each board's Cholesky factor with identity on padded trailing rows/cols and 0 root
            d_cnt = boards[0].factors.shape[1]
            eye = torch.eye(width, dtype=boards[0].factors.dtype, device=boards[0].factors.device)
            zero_f = eye.expand(1, d_cnt, width, width).clone()
            zero_r = boards[0].roots.new_zeros((1, d_cnt, width))
            f_list = [zero_f]
            r_list = [zero_r]
            for b in boards:
                bw = b.factors.shape[-1]
                if bw < width:
                    pad_f = eye.expand(len(b), d_cnt, width, width).clone()
                    pad_f[..., :bw, :bw] = b.factors
                    f_list.append(pad_f)
                    r_list.append(F.pad(b.roots, (0, width - bw)))
                else:
                    f_list.append(b.factors)
                    r_list.append(b.roots)
            factors = torch.cat(f_list)
            roots = torch.cat(r_list)
        return cls(
            base.features, base.rows, base.coef, base.norm,
            kernel_mode=boards[0].kernel_mode,
            groups=boards[0].groups,
            tau=boards[0].tau,
            v_rms=v_rms,
            factors=factors,
            roots=roots,
            ratios=ratios,
            wiener_snr=wiener_snr,
        )

    def __getitem__(self, index):
        if isinstance(index, int) or (torch.is_tensor(index) and index.dim() == 0):
            row = self.rows[index]
            written = dispatch_features(
                self.features[row].double(), kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau
            )
            return written.mT @ self.coef[index]
        sub = DualBoard.__getitem__(self, index)
        return VariantDualBoard(
            sub.features, sub.rows, sub.coef, sub.norm,
            kernel_mode=self.kernel_mode,
            groups=self.groups,
            tau=self.tau,
            v_rms=None if self.v_rms is None else self.v_rms[index],
            factors=None if self.factors is None else self.factors[index],
            roots=None if self.roots is None else self.roots[index],
            ratios=None if self.ratios is None else self.ratios[index],
            wiener_snr=None if self.wiener_snr is None else self.wiener_snr[index],
        )

    def read_full(self, depth: int, query_addr: torch.Tensor, indices: torch.Tensor, *, return_wiener: bool = False):
        """Return (value, norm, hit_or_None, v_rms_or_None[, wiener_or_None]) with shapes (B, T, ...)."""
        address = self.features[self.rows[indices[:, -1]], depth]  # (B, W, KEYS)
        if self.ratios is not None:
            k_lin, k_quad = multipole_split_kernel(query_addr, address, groups=self.groups)
            r_idx = self.ratios[indices, depth]  # (B, T)
            kernel = r_idx[..., None] * k_lin + k_quad
        else:
            kernel = dispatch_kernel(
                query_addr, address, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau
            )  # (B, T, W) fp64
            r_idx = None
        read = (kernel[..., None, :] @ self.coef[indices, depth]).squeeze(-2)
        norm = self.norm[indices, depth][..., None]
        v_rms = None if self.v_rms is None else self.v_rms[indices, depth][..., None].to(query_addr.dtype)
        wiener = None if self.wiener_snr is None else self.wiener_snr[indices, depth].to(query_addr.dtype)
        hit = None
        if self.factors is not None and self.roots is not None:
            B, T, W = kernel.shape
            hit_out = kernel.new_zeros((B, T, 1))
            if W > 0:
                k_f = kernel.to(self.factors.dtype)
                for b in range(B):
                    row_idx = indices[b]  # (T,)
                    t0 = 0
                    idx_list = row_idx.tolist()
                    while t0 < T:
                        p_id = idx_list[t0]
                        t1 = t0 + 1
                        while t1 < T and idx_list[t1] == p_id:
                            t1 += 1
                        L = self.factors[p_id, depth]  # (W, W)
                        rt = self.roots[p_id, depth]   # (W,)
                        rhs = (k_f[b, t0:t1] * rt[None, :]).mT  # (W, count)
                        z = torch.linalg.solve_triangular(L, rhs, upper=False)
                        hit_out[b, t0:t1, 0] = z.square().sum(dim=0).to(hit_out.dtype)
                        t0 = t1
            if r_idx is not None:
                _, rq = _unit_heads(query_addr.double(), groups=self.groups)
                head_dim = KEYS // self.groups
                r_mean = rq.squeeze(-1).mean(dim=-1)  # (B, T)
                q_self = ((r_idx * float(head_dim) + float(head_dim - 1)) / float(2 * head_dim - 1)) * r_mean
                hit_out = hit_out / q_self[..., None].clamp_min(1e-30)
            hit = hit_out.clamp(0.0, 1.0).to(query_addr.dtype)
        if return_wiener:
            return read.to(query_addr.dtype), norm.to(query_addr.dtype), hit, v_rms, wiener
        return read.to(query_addr.dtype), norm.to(query_addr.dtype), hit, v_rms


@dataclass(frozen=True)
class VariantPrimalPrefix:
    """Explicit O(1) primal board reads supporting kernel_mode, fixed_ridge, banded ridge, hit p(q), v_rms & Wiener SNR."""

    writes: object
    ends: tuple[int, ...]
    kernel_mode: str = "multipole"
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    fixed_ridge: float | None = None
    banded_frob_ridge: tuple[float, float] | None = None
    need_hit: bool = False
    need_vrms: bool = False
    need_wiener: bool = False
    content_weighted_vrms: bool = False
    cache: dict = field(default_factory=dict, compare=False)

    def read_full(self, depth: int, query_addr: torch.Tensor, *, return_wiener: bool = False):
        writes = self.writes
        addr = writes.features[depth]
        gates = writes.gates[depth]
        values = writes.values[depth]
        width = variant_feature_width(self.kernel_mode, groups=self.groups)
        gram = addr.new_zeros((width, width), dtype=torch.float64)
        moment = addr.new_zeros((width, values.shape[-1]), dtype=torch.float64)
        mass = addr.new_zeros((), dtype=torch.float64)
        v_energy = addr.new_zeros((), dtype=torch.float64)
        v_energy2 = addr.new_zeros((), dtype=torch.float64) if self.content_weighted_vrms else None
        e_diag = addr.new_zeros((values.shape[-1],), dtype=torch.float64) if self.need_wiener else None
        final_cache = self.cache.setdefault(depth, {})
        prev_end = 0
        out_vals, out_norms, out_hits, out_vrms, out_wiener = [], [], [], [], []
        idx = 0
        n_tok = len(self.ends)
        while idx < n_tok:
            end = self.ends[idx]
            stop = idx + 1
            while stop < n_tok and self.ends[stop] == end:
                stop += 1
            count = stop - idx
            if end == 0:
                out_vals.append(query_addr.new_zeros((count, values.shape[-1])))
                out_norms.append(query_addr.new_zeros((count, 1)))
                if self.need_hit:
                    out_hits.append(query_addr.new_zeros((count, 1)))
                if self.need_hit or self.need_vrms:
                    out_vrms.append(query_addr.new_zeros((count, 1)))
                if self.need_wiener:
                    out_wiener.append(query_addr.new_zeros((count, values.shape[-1])))
            else:
                cached = final_cache.get(end) if end == self.ends[-1] else None
                if cached is None:
                    if end > prev_end:
                        m_out = variant_primal_moments(
                            addr[prev_end:end], gates[prev_end:end], values[prev_end:end],
                            kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
                            return_e2=self.content_weighted_vrms, return_e_diag=self.need_wiener,
                        )
                        dg, dm, dmass, de = m_out[:4]
                        pos_m = 4
                        if self.content_weighted_vrms:
                            v_energy2 = v_energy2 + m_out[pos_m]
                            pos_m += 1
                        if self.need_wiener:
                            e_diag = e_diag + m_out[pos_m]
                        gram = gram + dg
                        moment = moment + dm
                        mass = mass + dmass
                        v_energy = v_energy + de
                        prev_end = end
                    solved = variant_primal_solve(
                        gram, moment, mass, v_energy,
                        v_energy2=v_energy2, e_diag=e_diag,
                        fixed_ridge=self.fixed_ridge,
                        banded_frob_ridge=self.banded_frob_ridge,
                    )
                    if end == self.ends[-1]:
                        final_cache[end] = solved
                else:
                    solved = cached
                if self.need_wiener:
                    table, norm, factor, ridge, v_rms, wiener_snr = solved
                else:
                    table, norm, factor, ridge, v_rms = solved
                    wiener_snr = None
                q_phi = dispatch_features(
                    query_addr[idx:stop].double(), kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau
                )  # (count, D)
                out_vals.append((q_phi @ table).to(query_addr.dtype))
                out_norms.append(norm.to(query_addr.dtype).expand(count, 1))
                if self.need_hit:
                    z = torch.linalg.solve_triangular(factor, q_phi.mT, upper=False)  # (D, count)
                    if ridge.ndim > 0:
                        psi_sq = (q_phi.square() / ridge[None, :]).sum(dim=-1)
                        hit_val = ((psi_sq - z.square().sum(dim=0)) / psi_sq.clamp_min(1e-30)).clamp(0.0, 1.0)
                    else:
                        phi_sq = q_phi.square().sum(dim=-1)
                        hit_val = (phi_sq - ridge * z.square().sum(dim=0)).clamp(0.0, 1.0)
                    out_hits.append(hit_val[:, None].to(query_addr.dtype))
                if self.need_hit or self.need_vrms:
                    out_vrms.append(v_rms.to(query_addr.dtype).expand(count, 1))
                if self.need_wiener:
                    out_wiener.append(wiener_snr.to(query_addr.dtype).expand(count, values.shape[-1]))
            idx = stop
        vals = torch.cat(out_vals, dim=0)
        norms = torch.cat(out_norms, dim=0)
        hits_t = torch.cat(out_hits, dim=0) if self.need_hit else None
        vrms_t = torch.cat(out_vrms, dim=0) if (self.need_hit or self.need_vrms) else None
        wiener_t = torch.cat(out_wiener, dim=0) if self.need_wiener else None
        if return_wiener:
            return vals, norms, hits_t, vrms_t, wiener_t
        return vals, norms, hits_t, vrms_t

    def sized(self, width: int, *, left: bool = False):
        if left:
            ends = (0,) * (width - len(self.ends)) + self.ends
        else:
            ends = self.ends + (self.ends[-1],) * (width - len(self.ends))
        return VariantPrimalPrefix(
            self.writes, ends, self.kernel_mode, self.groups, self.tau,
            self.fixed_ridge, self.banded_frob_ridge, self.need_hit, self.need_vrms, self.need_wiener,
            self.content_weighted_vrms, self.cache,
        )

    def last(self):
        return VariantPrimalPrefix(
            self.writes, self.ends[-1:], self.kernel_mode, self.groups, self.tau,
            self.fixed_ridge, self.banded_frob_ridge, self.need_hit, self.need_vrms, self.need_wiener,
            self.content_weighted_vrms, self.cache,
        )


@dataclass(frozen=True)
class VariantPrimalDelivery:
    rows: tuple[VariantPrimalPrefix, ...]

    def read_full(self, depth: int, query_addr: torch.Tensor, *, return_wiener: bool = False):
        if return_wiener:
            parts = [row.read_full(depth, q, return_wiener=True) for row, q in zip(self.rows, query_addr, strict=True)]
        else:
            parts = [row.read_full(depth, q) for row, q in zip(self.rows, query_addr, strict=True)]
        vals = torch.stack([p[0] for p in parts])
        norms = torch.stack([p[1] for p in parts])
        hits = None if parts[0][2] is None else torch.stack([p[2] for p in parts])
        vrms = None if parts[0][3] is None else torch.stack([p[3] for p in parts])
        if return_wiener:
            wiener = None if parts[0][4] is None else torch.stack([p[4] for p in parts])
            return vals, norms, hits, vrms, wiener
        return vals, norms, hits, vrms


def variant_prefix_tables(
    writes,
    ticks,
    *,
    kernel_mode: str = "multipole",
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    fixed_ridge: float | None = None,
    banded_frob_ridge: tuple[float, float] | None = None,
    need_hit: bool = False,
    need_vrms: bool = False,
    need_wiener: bool = False,
    content_weighted_vrms: bool = False,
    spd: bool = True,
    pinned: bool = False,
):
    stops, indices = prefix_ends(writes, ticks)
    ends = (
        host_tensor(stops, writes.features.device)
        if spd or pinned
        else writes.features.new_tensor(stops, dtype=torch.long)
    )
    count = writes.features.shape[-2]
    track_vrms = need_hit or need_vrms
    if not count:
        shape = (len(ends), len(DEPTHS))
        z_coef = writes.values.new_zeros((*shape, 0, writes.values.shape[-1]), dtype=torch.float64)
        z_norm = writes.values.new_zeros(shape, dtype=torch.float64)
        z_vrms = writes.values.new_zeros(shape, dtype=torch.float64) if track_vrms else None
        z_fac = writes.values.new_zeros((*shape, 0, 0), dtype=torch.float64) if need_hit else None
        z_rt = writes.values.new_zeros((*shape, 0), dtype=torch.float64) if need_hit else None
        z_rat = writes.values.new_ones(shape, dtype=torch.float64) if banded_frob_ridge is not None else None
        z_wie = writes.values.new_zeros((*shape, writes.values.shape[-1]), dtype=torch.float64) if need_wiener else None
        board = VariantDualBoard(
            writes.features[None], ends.new_zeros(len(ends)), z_coef, z_norm,
            kernel_mode=kernel_mode, groups=groups, tau=tau,
            v_rms=z_vrms, factors=z_fac, roots=z_rt, ratios=z_rat, wiener_snr=z_wie,
        )
        return board, indices

    gates = writes.gates.double()
    values = writes.values.double()
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (writes.features, gates, values))
    if banded_frob_ridge is not None:
        split_fn = lambda a: multipole_split_kernel(a, a, groups=groups)
        g_lin, g_quad = checkpoint(split_fn, writes.features, use_reentrant=False, preserve_rng_state=False) if grad else split_fn(writes.features)
        kernel = None
    else:
        gram_fn = lambda a: dispatch_kernel(a, a, kernel_mode=kernel_mode, groups=groups, tau=tau)
        kernel = checkpoint(gram_fn, writes.features, use_reentrant=False, preserve_rng_state=False) if grad else gram_fn(writes.features)
        g_lin = g_quad = None

    coefs, norms, vrms_list, fac_list, root_list, ratio_list, wiener_list = [], [], [], [], [], [], []
    f_dtype = torch.float64 if grad else torch.float32
    dev = writes.features.device
    eye_full = torch.eye(count, dtype=f_dtype, device=dev) if need_hit else None
    for start, stop, width in solve_chunks(stops, len(DEPTHS)):
        if banded_frob_ridge is not None:
            def fn_b(gl, gq, g, v, e, w=width):
                return variant_dual_solve_chunk_banded(
                    gl, gq, g, v, e, w, banded_frob_ridge=banded_frob_ridge, groups=groups,
                    need_factor=need_hit, need_wiener=need_wiener, content_weighted_vrms=content_weighted_vrms,
                )
            coef, norm, v_rms, fac, rt, ratio, w_snr = (
                checkpoint(fn_b, g_lin, g_quad, gates, values, ends[start:stop], use_reentrant=False, preserve_rng_state=False)
                if grad else fn_b(g_lin, g_quad, gates, values, ends[start:stop])
            )
            ratio_list.append(ratio)
            if need_wiener:
                wiener_list.append(w_snr)
        else:
            def fn(k, g, v, e, w=width):
                return variant_dual_solve_chunk(
                    k, g, v, e, w, fixed_ridge=fixed_ridge, need_factor=need_hit,
                    content_weighted_vrms=content_weighted_vrms,
                )
            coef, norm, v_rms, fac, rt = (
                checkpoint(fn, kernel, gates, values, ends[start:stop], use_reentrant=False, preserve_rng_state=False)
                if grad else fn(kernel, gates, values, ends[start:stop])
            )
            if need_wiener:
                k_vis = kernel[..., :width, :width]
                e_sub = ends[start:stop]
                ends_2d = e_sub[:, None] if e_sub.ndim == 1 else e_sub
                seen = (torch.arange(width, device=dev) < ends_2d[..., None]).to(torch.float64)
                gd = gates[..., :width] * seen
                vd = values[..., :width, :]
                e_diag = (gd[..., None] * vd.square()).sum(dim=-2)
                fit_diag = (gd[..., None] * vd * ((k_vis * seen[..., :, None] * seen[..., None, :]) @ coef)).sum(dim=-2)
                wiener_list.append((fit_diag / e_diag.clamp_min(1e-12)).clamp(0.0, 1.0))
        coefs.append(F.pad(coef, (0, 0, 0, count - width)))
        norms.append(norm)
        if track_vrms:
            vrms_list.append(v_rms)
        if need_hit:
            fac_c, rt_c = fac.to(f_dtype), rt.to(f_dtype)
            if width < count:
                pad_f = eye_full.expand(stop - start, len(DEPTHS), count, count).clone()
                pad_f[..., :width, :width] = fac_c
                fac_list.append(pad_f)
                root_list.append(F.pad(rt_c, (0, count - width)))
            else:
                fac_list.append(fac_c)
                root_list.append(rt_c)

    board = VariantDualBoard(
        writes.features[None],
        ends.new_zeros(len(ends)),
        torch.cat(coefs),
        torch.cat(norms),
        kernel_mode=kernel_mode,
        groups=groups,
        tau=tau,
        v_rms=torch.cat(vrms_list) if track_vrms else None,
        factors=torch.cat(fac_list) if need_hit else None,
        roots=torch.cat(root_list) if need_hit else None,
        ratios=torch.cat(ratio_list) if banded_frob_ridge is not None else None,
        wiener_snr=torch.cat(wiener_list) if need_wiener else None,
    )
    return board, indices


def variant_joined(deliveries, width: int, *, left: bool = False, spd: bool = True):
    boards, rows, offset = [], [], 1
    for board, indices in deliveries:
        boards.append(board)
        row = [i + offset for i in indices]
        padding = width - len(row)
        rows.append(([0] * padding + row) if left else (row + [row[-1]] * padding))
        offset += len(board)
    board = VariantDualBoard.join_variant(boards)
    device = boards[0].rows.device
    return Delivery(board, host_tensor(rows, device) if spd else torch.tensor(rows, device=device))


def _batched_dual_hit(
    k_slice: torch.Tensor,
    factor: torch.Tensor,
    root: torch.Tensor,
    prefixes: torch.Tensor,
    rows: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Vectorized exact dual hit p(q) = ||L^{-1}(root * k_q)||^2 with zero Python loops.

    Supports both single-bank k_slice (N, W) -> (N,) and multi-bank k_slice (N, M, W) -> (N, M).
    Splits buckets into small (count <= 2) and large (count > 2) tiers so prompt-prefix tokens
    never pad to the answer-tail bucket length.
    """
    n_tok = k_slice.shape[0]
    multibank = k_slice.ndim == 3
    if n_tok == 0:
        return k_slice.new_zeros((0, k_slice.shape[1]) if multibank else (0,))
    device = k_slice.device
    pair_keys = prefixes * batch_size + rows
    uniq, inv = torch.unique(pair_keys, return_inverse=True)
    perm = torch.argsort(inv)
    sorted_inv = inv[perm]
    counts = torch.bincount(sorted_inv, minlength=len(uniq))
    starts = torch.cumsum(counts, dim=0) - counts
    pos_in_bucket = torch.arange(n_tok, device=device) - starts[sorted_inv]
    u_p = uniq // batch_size
    u_r = uniq % batch_size
    L_uniq = factor[u_p, u_r]
    rt_uniq = root[u_p, u_r]
    width = k_slice.shape[-1]

    def solve_tier(u_idx, tok_idx, local_b, local_pos, max_c):
        L_sub = L_uniq[u_idx]
        rt_sub = rt_uniq[u_idx]
        rhs_sorted = k_slice[tok_idx] * rt_sub[local_b]
        if multibank:
            M = k_slice.shape[1]
            rhs_pad = k_slice.new_zeros((len(u_idx), max_c, M, width)).index_put(
                (local_b, local_pos), rhs_sorted
            )
            z_pad = torch.linalg.solve_triangular(L_sub, rhs_pad.permute(0, 2, 3, 1), upper=False)
            sq_pad = z_pad.square().sum(dim=-2)
            return sq_pad.transpose(1, 2)[local_b, local_pos]
        rhs_pad = k_slice.new_zeros((len(u_idx), max_c, width)).index_put(
            (local_b, local_pos), rhs_sorted
        )
        z_pad = torch.linalg.solve_triangular(L_sub, rhs_pad.mT, upper=False)
        sq_pad = z_pad.square().sum(dim=-2)
        return sq_pad[local_b, local_pos]

    is_large = counts > 2
    counts_list = counts.tolist()
    max_s = max((c for c in counts_list if c <= 2), default=0)
    max_l = max((c for c in counts_list if c > 2), default=0)
    out_shape = (n_tok, k_slice.shape[1]) if multibank else (n_tok,)
    if not (max_l and max_s):
        max_c = max(max_s, max_l)
        hit_sorted = solve_tier(
            torch.arange(len(uniq), device=device), perm, sorted_inv, pos_in_bucket, max_c
        )
        return k_slice.new_zeros(out_shape).index_put((perm,), hit_sorted)

    u_small = torch.nonzero(~is_large, as_tuple=False).squeeze(-1)
    u_large = torch.nonzero(is_large, as_tuple=False).squeeze(-1)
    remap = torch.empty(len(uniq), dtype=torch.long, device=device)
    remap[u_small] = torch.arange(len(u_small), device=device)
    remap[u_large] = torch.arange(len(u_large), device=device)
    tok_large = is_large[sorted_inv]
    tok_small = ~tok_large
    hit_s = solve_tier(
        u_small, perm[tok_small], remap[sorted_inv[tok_small]], pos_in_bucket[tok_small],
        max_s,
    )
    hit_l = solve_tier(
        u_large, perm[tok_large], remap[sorted_inv[tok_large]], pos_in_bucket[tok_large],
        max_l,
    )
    return (
        k_slice.new_zeros(out_shape)
        .index_put((perm[tok_small],), hit_s)
        .index_put((perm[tok_large],), hit_l)
    )


@dataclass(frozen=True)
class VariantSolvedBoard:
    """Fast batched dual training board supporting kernel_mode, fixed_ridge, banded ridge, hit p(q), v_rms & Wiener SNR."""

    writes: tuple
    chunks: tuple
    order: torch.Tensor
    retain_solves: bool
    kernel_mode: str = "multipole"
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    fixed_ridge: float | None = None
    banded_frob_ridge: tuple[float, float] | None = None
    need_hit: bool = False
    need_vrms: bool = False
    need_wiener: bool = False
    content_weighted_vrms: bool = False
    final_tables: list = field(default_factory=list)
    keep_intermediates: bool = False

    def _chunk_read_full(
        self, chunk: ReadChunk, kernel, coef, norm, v_rms, factor, root,
        *, ratio=None, wiener_snr=None, k_quad=None, q_r_mean=None, kernel_b2=None, k_quad_b2=None,
    ):
        vw = coef.shape[-1]
        block = max(1, SOLVE_BYTES * 4 // (8 * chunk.width * vw))
        values, values_b2, bounds, hits, vrms_out, wiener_out = [], [], [], [], [], []
        track_vrms = self.need_hit or self.need_vrms
        head_dim = KEYS // self.groups
        for tokens, rows, prefixes in zip(*(x.split(block) for x in (chunk.tokens, chunk.rows, chunk.prefixes)), strict=True):
            if ratio is not None:
                r_tok = ratio[prefixes, rows]  # (N_tok,)
                k_slice = r_tok[:, None] * kernel[tokens, :chunk.width] + k_quad[tokens, :chunk.width]
            else:
                r_tok = None
                k_slice = kernel[tokens, :chunk.width]  # (N_tok, W)
            # MPS: index_select's backward (index_add) is ~2x faster than advanced indexing's; CUDA keeps the
            # deterministic advanced-indexing backward (index_add is atomic there) and its exact numerics
            mps = coef.device.type == "mps"
            if mps:
                coef_tok = coef.flatten(0, 1).index_select(0, prefixes * coef.shape[1] + rows)
            val = (k_slice.unsqueeze(1) @ (coef_tok if mps else coef[prefixes, rows])).squeeze(1).float()
            values.append(val)
            if kernel_b2 is not None:
                if r_tok is not None and k_quad_b2 is not None:
                    k2_slice = r_tok[:, None] * kernel_b2[tokens, :chunk.width] + k_quad_b2[tokens, :chunk.width]
                else:
                    k2_slice = kernel_b2[tokens, :chunk.width]
                val2 = (k2_slice.unsqueeze(1) @ (coef_tok if mps else coef[prefixes, rows])).squeeze(1).float()
                values_b2.append(val2)
            bounds.append(norm[prefixes, rows, None].float())
            if track_vrms:
                vrms_out.append(v_rms[prefixes, rows, None].float())
            if self.need_hit:
                hit_vec = _batched_dual_hit(k_slice, factor, root, prefixes, rows, coef.shape[1])
                if r_tok is not None:
                    q_self = ((r_tok * float(head_dim) + float(head_dim - 1)) / float(2 * head_dim - 1)) * q_r_mean[tokens]
                    hit_vec = hit_vec / q_self.clamp_min(1e-30)
                hits.append(hit_vec.clamp(0.0, 1.0).unsqueeze(-1).float())
            if self.need_wiener:
                wiener_out.append(wiener_snr[prefixes, rows].float())
        out = [torch.cat(values), torch.cat(bounds)]
        if self.need_hit:
            out.append(torch.cat(hits))
        if track_vrms:
            out.append(torch.cat(vrms_out))
        if self.need_wiener:
            out.append(torch.cat(wiener_out))
        if kernel_b2 is not None:
            out.append(torch.cat(values_b2))
        return tuple(out)

    def read_rows(self, depth: int, hidden: torch.Tensor, query_address_fn, *, return_wiener: bool = False, query_address_fn_b2=None):
        width = max(w.features.shape[-2] for w in self.writes)
        if not width:
            vw = self.writes[0].values.shape[-1] if self.writes else VALUE_WIDTH
            z_val = hidden.new_zeros((*hidden.shape[:-1], vw), dtype=torch.float32)
            z_one = hidden.new_zeros((*hidden.shape[:-1], 1), dtype=torch.float32)
            hit_z = z_one if self.need_hit else None
            vrms_z = z_one if (self.need_hit or self.need_vrms) else None
            wie_z = z_val if self.need_wiener else None
            if query_address_fn_b2 is not None:
                return (z_val, z_val, z_one, hit_z, vrms_z, wie_z) if return_wiener else (z_val, z_val, z_one, hit_z, vrms_z)
            if return_wiener:
                return z_val, z_one, hit_z, vrms_z, wie_z
            return z_val, z_one, hit_z, vrms_z

        addresses = torch.stack([
            F.pad(w.features[depth], (0, 0, 0, width - w.features.shape[-2])) for w in self.writes
        ])
        banded = self.banded_frob_ridge is not None
        final = depth == len(DEPTHS) - 1
        reuse = final and bool(self.final_tables)

        if banded:
            def products_b(source, hidden_in):
                q_addr = query_address_fn(hidden_in)
                gl, gq, kl, kq = multipole_split_gram_and_kernel(q_addr, source, groups=self.groups, need_gram=not reuse)
                _, rq = _unit_heads(q_addr.double(), groups=self.groups)
                r_mean = rq.squeeze(-1).mean(dim=-1).flatten(0, 1)
                if query_address_fn_b2 is not None:
                    q_addr2 = query_address_fn_b2(hidden_in)
                    _, _, kl2, kq2 = multipole_split_gram_and_kernel(q_addr2, source, groups=self.groups, need_gram=False)
                    return gl, gq, kl.flatten(0, 1), kq.flatten(0, 1), r_mean, kl2.flatten(0, 1), kq2.flatten(0, 1)
                return gl, gq, kl.flatten(0, 1), kq.flatten(0, 1), r_mean

            if self.keep_intermediates and torch.is_grad_enabled():
                pb_out = checkpoint(
                    products_b, addresses, hidden,
                    use_reentrant=False, preserve_rng_state=False, context_fn=projection_contexts,
                )
            else:
                pb_out = recompute(products_b, addresses, hidden)
            if query_address_fn_b2 is not None:
                g_lin, g_quad, k_lin, k_quad, q_r_mean, k_lin2, k_quad2 = pb_out
            else:
                g_lin, g_quad, k_lin, k_quad, q_r_mean = pb_out
                k_lin2 = k_quad2 = None
            if not reuse:
                gates = torch.stack([F.pad(w.gates[depth], (0, width - w.gates.shape[-1])) for w in self.writes]).double()
                values = torch.stack([F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2])) for w in self.writes]).double()
            reads = []
            for i, chunk in enumerate(self.chunks):
                if reuse:
                    coef, norm, v_rms, fac, rt, ratio, w_snr = self.final_tables[i]
                    if k_lin2 is not None:
                        reads.append(self._chunk_read_full(
                            chunk, k_lin, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=k_quad, q_r_mean=q_r_mean,
                            kernel_b2=k_lin2, k_quad_b2=k_quad2,
                        ))
                    else:
                        reads.append(self._chunk_read_full(
                            chunk, k_lin, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=k_quad, q_r_mean=q_r_mean,
                        ))
                    continue

                def run_solve_b(gl_m, gq_m, gt, val, ch=chunk):
                    return variant_dual_solve_chunk_banded(
                        gl_m, gq_m, gt, val, ch.ends, ch.width,
                        banded_frob_ridge=self.banded_frob_ridge, groups=self.groups,
                        need_factor=self.need_hit, need_wiener=self.need_wiener,
                        content_weighted_vrms=self.content_weighted_vrms,
                    )

                if final or self.retain_solves:
                    tables_b = run_solve_b(g_lin, g_quad, gates, values) if self.retain_solves else recompute(run_solve_b, g_lin, g_quad, gates, values)
                    if final:
                        self.final_tables.append(tables_b)
                    coef, norm, v_rms, fac, rt, ratio, w_snr = tables_b
                    if k_lin2 is not None:
                        reads.append(self._chunk_read_full(
                            chunk, k_lin, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=k_quad, q_r_mean=q_r_mean,
                            kernel_b2=k_lin2, k_quad_b2=k_quad2,
                        ))
                    else:
                        reads.append(self._chunk_read_full(
                            chunk, k_lin, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=k_quad, q_r_mean=q_r_mean,
                        ))
                elif k_lin2 is not None:
                    def solve_read_b2(kl_t, kq_t, rm_t, kl2_t, kq2_t, gl_m, gq_m, gt, val, ch=chunk, rsb=run_solve_b):
                        coef, norm, v_rms, fac, rt, ratio, w_snr = rsb(gl_m, gq_m, gt, val)
                        return self._chunk_read_full(
                            ch, kl_t, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=kq_t, q_r_mean=rm_t,
                            kernel_b2=kl2_t, k_quad_b2=kq2_t,
                        )
                    reads.append(recompute(solve_read_b2, k_lin, k_quad, q_r_mean, k_lin2, k_quad2, g_lin, g_quad, gates, values))
                else:
                    def solve_read_b(kl_t, kq_t, rm_t, gl_m, gq_m, gt, val, ch=chunk, rsb=run_solve_b):
                        coef, norm, v_rms, fac, rt, ratio, w_snr = rsb(gl_m, gq_m, gt, val)
                        return self._chunk_read_full(
                            ch, kl_t, coef, norm, v_rms, fac, rt,
                            ratio=ratio, wiener_snr=w_snr, k_quad=kq_t, q_r_mean=rm_t,
                        )
                    reads.append(recompute(solve_read_b, k_lin, k_quad, q_r_mean, g_lin, g_quad, gates, values))
        else:
            def products(source, hidden_in):
                q_addr = query_address_fn(hidden_in)
                gram, kernel = dispatch_gram_and_kernel(
                    q_addr, source, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau, need_gram=not reuse
                )
                if query_address_fn_b2 is not None:
                    q_addr2 = query_address_fn_b2(hidden_in)
                    _, kernel2 = dispatch_gram_and_kernel(
                        q_addr2, source, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau, need_gram=False
                    )
                    return gram, kernel.flatten(0, 1), kernel2.flatten(0, 1)
                return gram, kernel.flatten(0, 1)

            if self.keep_intermediates and torch.is_grad_enabled():
                prod_out = checkpoint(
                    products, addresses, hidden,
                    use_reentrant=False, preserve_rng_state=False, context_fn=projection_contexts,
                )
            else:
                prod_out = recompute(products, addresses, hidden)
            if query_address_fn_b2 is not None:
                gram, kernel, kernel_b2 = prod_out
            else:
                gram, kernel = prod_out
                kernel_b2 = None

            if not reuse:
                gates = torch.stack([
                    F.pad(w.gates[depth], (0, width - w.gates.shape[-1])) for w in self.writes
                ]).double()
                values = torch.stack([
                    F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2])) for w in self.writes
                ]).double()

            reads = []
            for i, chunk in enumerate(self.chunks):
                if reuse:
                    if kernel_b2 is not None:
                        reads.append(recompute(lambda ch, k1, k2, *tb: self._chunk_read_full(ch, k1, *tb, kernel_b2=k2), chunk, kernel, kernel_b2, *self.final_tables[i]))
                    else:
                        reads.append(recompute(self._chunk_read_full, chunk, kernel, *self.final_tables[i]))
                    continue

                def run_solve(g_mat, gt, val, ends=chunk.ends, count=chunk.width):
                    return variant_dual_solve_chunk(
                        g_mat, gt, val, ends, count,
                        fixed_ridge=self.fixed_ridge,
                        need_factor=self.need_hit,
                        content_weighted_vrms=self.content_weighted_vrms,
                    )

                if final or self.retain_solves:
                    tables = run_solve(gram, gates, values) if self.retain_solves else recompute(run_solve, gram, gates, values)
                    if final:
                        self.final_tables.append(tables)
                    if kernel_b2 is not None:
                        reads.append(recompute(lambda ch, k1, k2, *tb: self._chunk_read_full(ch, k1, *tb, kernel_b2=k2), chunk, kernel, kernel_b2, *tables))
                    else:
                        reads.append(recompute(self._chunk_read_full, chunk, kernel, *tables))
                else:
                    if kernel_b2 is not None:
                        def solve_read2(kern, kern2, g_mat, gt, val, ch=chunk, rs=run_solve):
                            return self._chunk_read_full(ch, kern, *rs(g_mat, gt, val), kernel_b2=kern2)
                        reads.append(recompute(solve_read2, kernel, kernel_b2, gram, gates, values))
                    else:
                        def solve_read(kern, g_mat, gt, val, ch=chunk, rs=run_solve):
                            return self._chunk_read_full(ch, kern, *rs(g_mat, gt, val))
                        reads.append(recompute(solve_read, kernel, gram, gates, values))

        stacked = tuple(
            torch.cat(parts)[self.order].reshape(*hidden.shape[:-1], -1)
            for parts in zip(*reads, strict=True)
        )
        pos = 2
        val_t, norm_t = stacked[0], stacked[1]
        hit_t = None
        if self.need_hit:
            hit_t = stacked[pos]
            pos += 1
        vrms_t = None
        if self.need_hit or self.need_vrms:
            vrms_t = stacked[pos]
            pos += 1
        wiener_t = None
        if self.need_wiener:
            wiener_t = stacked[pos]
            pos += 1
        if query_address_fn_b2 is not None:
            val2_t = stacked[pos]
            if return_wiener:
                return val_t, val2_t, norm_t, hit_t, vrms_t, wiener_t
            return val_t, val2_t, norm_t, hit_t, vrms_t
        if return_wiener:
            return val_t, norm_t, hit_t, vrms_t, wiener_t
        return val_t, norm_t, hit_t, vrms_t


def _variant_solve_chunks(stops, batch: int, value_width: int = VALUE_WIDTH):
    start = 0
    while start < len(stops):
        stop = start + 1
        while stop < len(stops):
            w = max(stops[stop], 1)
            if (stop + 1 - start) * max(w * w, w * value_width) * 8 * batch > SOLVE_BYTES:
                break
            stop += 1
        yield start, stop, max(stops[stop - 1], 1)
        start = stop


def variant_solved_delivery(
    jobs,
    width: int,
    device: torch.device,
    *,
    kernel_mode: str = "multipole",
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    fixed_ridge: float | None = None,
    banded_frob_ridge: tuple[float, float] | None = None,
    need_hit: bool = False,
    need_vrms: bool = False,
    need_wiener: bool = False,
    content_weighted_vrms: bool = False,
    keep_intermediates: bool = False,
):
    writes, ends, indices = zip(*jobs, strict=True)
    prefix_count = max(map(len, ends))
    schedule = tuple(zip(*(e + [e[-1]] * (prefix_count - len(e)) for e in ends), strict=True))
    stops = [max(e) for e in schedule]
    matrix, rhs = 0, 0
    order = [0] * (len(writes) * width)
    chunks, placed = [], 0
    vw = writes[0].values.shape[-1] if writes else VALUE_WIDTH
    for start, stop, count in _variant_solve_chunks(stops, len(writes), vw):
        matrix += (stop - start) * len(writes) * count**2 * 8
        rhs += (stop - start) * len(writes) * count * vw * 8
        tokens, rows, local = [], [], []
        for row, prefixes in enumerate(indices):
            if prefixes[-1] < start:
                continue
            left = bisect_left(prefixes, start)
            right = width if prefixes[-1] < stop else bisect_left(prefixes, stop)
            for token in range(left, right):
                tokens.append(row * width + token)
                rows.append(row)
                local.append(prefixes[min(token, len(prefixes) - 1)] - start)
                order[tokens[-1]] = placed
                placed += 1
        chunks.append(
            ReadChunk(
                count,
                host_tensor(schedule[start:stop], device),
                host_tensor(tokens, device),
                host_tensor(rows, device),
                host_tensor(local, device),
                True,
            )
        )
    retain_solves = len(DEPTHS) * (6 * matrix + 8 * rhs) <= SOLVE_BYTES
    return Delivery(
        VariantSolvedBoard(
            writes, tuple(chunks), host_tensor(order, device), retain_solves,
            kernel_mode=kernel_mode, groups=groups, tau=tau,
            fixed_ridge=fixed_ridge, banded_frob_ridge=banded_frob_ridge,
            need_hit=need_hit, need_vrms=need_vrms, need_wiener=need_wiener,
            content_weighted_vrms=content_weighted_vrms,
            keep_intermediates=keep_intermediates,
        ),
        None,
    )


# ---------------------------------------------------------------------------
# VariantTaylorP4Runner: clean subclass with composable #1/#2/#3/#4 flags
# ---------------------------------------------------------------------------


EMA_DECAYS = (0.5, 0.8, 0.92)
TRK_OFFSET = 192
TRK_DIM = KEYS - TRK_OFFSET


def f64_device(device: torch.device) -> torch.device:
    """Where float64 math runs: the tensor's own device, or the CPU for the Apple GPU (MPS has no float64)."""
    return torch.device("cpu") if device.type == "mps" else device


def _causal_ema_traces(
    hidden: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    decays: tuple[float, ...] = EMA_DECAYS,
    return_carry: bool = False,
):
    """Causal multi-scale EMA over rms_norm(hidden): c_t^{(r)} = rho_r c_{t-1}^{(r)} + (1 - rho_r) x_{t-1}."""
    x = F.rms_norm(hidden.float(), (hidden.shape[-1],), eps=1e-6)
    if valid is not None:
        x = x * valid[..., None].to(x.dtype)
    seq_len = x.shape[-2]
    r_cnt = len(decays)
    out_shape = (*x.shape[:-2], r_cnt, seq_len, x.shape[-1])
    if seq_len <= 1:
        traces = x.new_zeros(out_shape)
    else:
        wide = f64_device(x.device)
        idx = torch.arange(seq_len, device=wide)
        delta = idx[:, None] - idx[None, :] - 1
        lower = (delta >= 0).to(torch.float64)
        delta_pos = delta.clamp_min(0)
        weights = [
            ((1.0 - rho) * torch.pow(torch.tensor(rho, dtype=torch.float64, device=wide), delta_pos)) * lower
            for rho in decays
        ]
        mat = torch.stack(weights, dim=0).to(x.device, x.dtype)  # (R, T, T)
        if x.ndim == 2:
            traces = mat @ x.unsqueeze(0)  # (R, T, W)
        else:
            traces = mat.unsqueeze(0) @ x.unsqueeze(-3)  # (B, R, T, W)
        if valid is not None:
            traces = traces * valid[..., None, :, None].to(traces.dtype)
    if not return_carry:
        return traces
    if seq_len == 0:
        carry = x.new_zeros((*x.shape[:-2], r_cnt, x.shape[-1]))
    else:
        rho_vec = x.new_tensor(decays).view(*((1,) * (x.ndim - 2)), r_cnt, 1)
        carry = rho_vec * traces[..., -1, :] + (1.0 - rho_vec) * x[..., -1:, :]
    return traces, carry


def _shift_one(tensor: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Shift sequence tensor right by 1 along time (dim -2), zeroing t=0 and any masked positions."""
    if valid is not None:
        tensor = tensor * valid[..., None].to(tensor.dtype)
    shifted = F.pad(tensor, (0, 0, 1, 0))[..., :-1, :]
    if valid is not None:
        shifted = shifted * valid[..., None].to(shifted.dtype)
    return shifted


class VariantTaylorP4Runner(TaylorPrimalP4Runner):
    """Composable architectural variants of TaylorPrimalP4Runner (zero edits to sealed P4 files)."""

    _depth0_mode = PerThread()
    _depth0_valid = PerThread()
    _prefill_last_h0 = PerThread()
    _decode_last_h0 = PerThread()
    _prefill_ema0 = PerThread()
    _decode_ema0 = PerThread()
    _trk_prev = PerThread()
    _prefill_trk = PerThread()
    _decode_trk = PerThread()
    _decode_trk_next = PerThread()
    _qo_state = PerThread()
    _q_tok1_emb = PerThread()
    _q_tok2_emb = PerThread()
    _prefill_last_tok = PerThread()
    _decode_last_tok = PerThread()

    def __init__(
        self,
        host,
        tokenizer,
        *,
        read_floor: float = 0.10,
        write_gate_start: float = 0.10,
        groups: int = TAYLOR_GROUPS,
        tau: float = TAYLOR_TAU,
        kernel_mode: str = "multipole",
        fixed_ridge: float | None = None,
        squelch_mode: str = "legacy",
        hit_floor: float = 0.0,
        null_anchor_gate: bool = False,
        self_whiten: bool = False,
        loreft_screen1: bool = False,
        singleton_fix: bool = False,
        screen3_multitoken: bool = False,
        value_width: int = VALUE_WIDTH,
        p1p2_conditioning: bool = False,
        banded_frob_ridge: tuple[float, float] | None = None,
        p3_qo_multibeam: bool = False,
        facet_rank: int = 0,
        vsa_ngram_keys: bool = False,
        force_primal: bool = False,
    ):
        self.p1p2_conditioning = bool(p1p2_conditioning)
        self.p3_qo_multibeam = bool(p3_qo_multibeam)
        self.facet_rank = int(facet_rank)
        if self.facet_rank not in (0, 4):
            raise ValueError(f"facet_rank={self.facet_rank} must be 0 (off) or 4")
        if self.p1p2_conditioning and not loreft_screen1:
            raise ValueError("p1p2_conditioning requires loreft_screen1=True")
        if self.p3_qo_multibeam and not (loreft_screen1 and screen3_multitoken):
            raise ValueError("p3_qo_multibeam requires loreft_screen1=True and screen3_multitoken=True")
        self.kernel_mode = "multipole_q15" if (self.p1p2_conditioning and kernel_mode == "multipole") else kernel_mode
        self.fixed_ridge = None if fixed_ridge is None else float(fixed_ridge)
        if banded_frob_ridge is not None:
            self.banded_frob_ridge = (float(banded_frob_ridge[0]), float(banded_frob_ridge[1]))
        elif self.p1p2_conditioning:
            self.banded_frob_ridge = (3e-4, 3e-4)
        else:
            self.banded_frob_ridge = None
        self.squelch_mode = squelch_mode
        self.hit_floor = float(hit_floor)
        self.null_anchor_gate = bool(null_anchor_gate)
        self.self_whiten = bool(self_whiten)
        self.loreft_screen1 = bool(loreft_screen1)
        self.singleton_fix = bool(singleton_fix)
        self.screen3_multitoken = bool(screen3_multitoken)
        self.value_width = int(value_width)
        if self.screen3_multitoken and not self.loreft_screen1:
            raise ValueError("screen3_multitoken requires loreft_screen1=True")
        super().__init__(
            host,
            tokenizer,
            read_floor=read_floor,
            write_gate_start=write_gate_start,
            groups=groups,
            tau=tau,
            vsa_ngram_keys=vsa_ngram_keys,
            force_primal=force_primal,
        )
        width = host.config.hidden_size
        if not (1 <= self.value_width <= width):
            raise ValueError(f"value_width={self.value_width} must be in [1, {width}]")
        vw = self.value_width
        if vw != VALUE_WIDTH:
            self.residuals = nn.ModuleList(Projection(width, vw, bias=False, zero=True) for _ in DEPTHS)
            self.match_gates = nn.ModuleDict({
                name: Projection(vw, 1, bias=False, zero=True) for name in LANDINGS
            })
        if self.null_anchor_gate:
            # Initialized near-open (0.80) so initial writes stay intact and CE pulls boilerplate toward 0
            self.value_gates = nn.ModuleList(Projection(width, 1, start=0.80) for _ in DEPTHS)
        else:
            self.value_gates = None
        if self.loreft_screen1:
            # 1. Full-width write value adapter (width -> vw), identity-start on [:vw]
            self.write_val_proj = nn.Linear(width, vw, bias=False)
            with torch.no_grad():
                self.write_val_proj.weight.zero_()
                self.write_val_proj.weight[:, :vw] = torch.eye(vw)
            # 2. LoReFT-style full-width read expanders (vw -> width), identity-start on [:vw]
            self.read_expand = nn.ModuleDict({
                name: nn.Linear(vw, width, bias=False) for name in LANDINGS
            })
            with torch.no_grad():
                for lin in self.read_expand.values():
                    lin.weight.zero_()
                    lin.weight[:vw, :vw] = torch.eye(vw)
            # 3. Match-gated "post" subspace erasure (width -> vw, identity-start; gate starts at 0.10)
            self.post_erase_proj = nn.Linear(width, vw, bias=False)
            with torch.no_grad():
                self.post_erase_proj.weight.zero_()
                self.post_erase_proj.weight[:, :vw] = torch.eye(vw)
            post_gate_in = width + vw if self.screen3_multitoken else vw
            self.post_erase_gate = Projection(post_gate_in, 1, start=0.10)
            # 4. Untied context-paired depth-0 keys: warm-start read_keys["0"] from write_keys[0]
            self.read_keys["0"] = deepcopy(self.write_keys[0])
            if self.screen3_multitoken:
                self.ema_decays = EMA_DECAYS
                self.write_keys_ema0 = nn.ModuleList(nn.Linear(width, KEYS, bias=False) for _ in self.ema_decays)
                self.read_keys_ema0 = nn.ModuleList(nn.Linear(width, KEYS, bias=False) for _ in self.ema_decays)
                # Split-band Vernier phase-lock carrier projections at depths d in {1, 2} (tracking heads 12..15)
                self.W_trk_write = nn.ModuleList(nn.Linear(vw, TRK_DIM, bias=False) for _ in (1, 2))
                self.W_trk_read = nn.ModuleList(nn.Linear(vw, TRK_DIM, bias=False) for _ in (1, 2))
                with torch.no_grad():
                    for lin in (*self.write_keys_ema0, *self.read_keys_ema0, *self.W_trk_write, *self.W_trk_read):
                        lin.weight.zero_()
            else:
                self.write_keys_prev0 = nn.Linear(width, 256, bias=False)
                self.read_keys_prev0 = nn.Linear(width, 256, bias=False)
                with torch.no_grad():
                    self.write_keys_prev0.weight.zero_()
                    self.read_keys_prev0.weight.zero_()
        if self.singleton_fix:
            # Local r_conf_sq-gated task-formatting bias so reader never offloads constant formatting onto req_1
            self.read_bias = nn.ParameterDict({name: nn.Parameter(torch.zeros(vw)) for name in LANDINGS})
        else:
            self.read_bias = None
        if self.p1p2_conditioning:
            # P1: bare-host surprisal scalar input into write_gates (zero-init keeps step 0 identical)
            self.write_surp_proj = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in DEPTHS)
            with torch.no_grad():
                for lin in self.write_surp_proj:
                    lin.weight.zero_()
            # P2: vw-dim vector landing gates replacing scalar read_gates/match_gates
            self.vec_read_gates = nn.ModuleDict({name: Projection(width, vw) for name in LANDINGS})
            self.vec_match_gates = nn.ModuleDict({name: Projection(vw, vw, bias=False, zero=True) for name in LANDINGS})
            for p in (*self.read_gates.parameters(), *self.match_gates.parameters()):
                p.requires_grad_(False)
        if self.p3_qo_multibeam:
            # P3.1: KV-clean state-conditioned low-rank delta-q / delta-o hooks on Anchor boundary layers
            qo_rank = 32
            self._qo_layers = tuple(i for i in (0, 1, 14, 15, 16, 17) if i < host.config.num_hidden_layers)
            self.qo_q_down = nn.ModuleDict()
            self.qo_q_up = nn.ModuleDict()
            self.qo_o_down = nn.ModuleDict()
            self.qo_o_up = nn.ModuleDict()
            for idx in self._qo_layers:
                key = str(idx)
                attn = self.host.model.layers[idx].self_attn
                q_dim = attn.q_proj.out_features
                o_dim = attn.o_proj.out_features
                qd, qu = nn.Linear(vw, qo_rank, bias=False), nn.Linear(qo_rank, q_dim, bias=False)
                od, ou = nn.Linear(vw, qo_rank, bias=False), nn.Linear(qo_rank, o_dim, bias=False)
                with torch.no_grad():
                    nn.init.normal_(qd.weight, std=0.02)
                    nn.init.normal_(qu.weight, std=1e-3)
                    nn.init.normal_(od.weight, std=0.02)
                    nn.init.normal_(ou.weight, std=1e-3)
                self.qo_q_down[key], self.qo_q_up[key] = qd, qu
                self.qo_o_down[key], self.qo_o_up[key] = od, ou
                src_depth = 0 if idx < 2 else 2
                attn.q_proj.register_forward_hook(self._make_qo_hook(key, src_depth, is_q=True))
                attn.o_proj.register_forward_hook(self._make_qo_hook(key, src_depth, is_q=False))
            # P3.2: Dual-beam parallel queries on the same solved board + bilinear cross-beam mixer
            self.read_keys_b2 = nn.ModuleDict({name: Projection(width, KEYS, bias=False) for name in LANDINGS})
            r_bi = min(vw, 128)
            self.beam_u1 = nn.ModuleDict({name: nn.Linear(vw, r_bi, bias=False) for name in LANDINGS})
            self.beam_u2 = nn.ModuleDict({name: nn.Linear(vw, r_bi, bias=False) for name in LANDINGS})
            self.beam_out = nn.ModuleDict({name: nn.Linear(r_bi, vw, bias=False) for name in LANDINGS})
            self.beam2_scale = nn.ParameterDict({name: nn.Parameter(torch.full((1,), 0.25)) for name in LANDINGS})
            with torch.no_grad():
                for name in LANDINGS:
                    nn.init.normal_(self.beam_u1[name].weight, std=0.02)
                    nn.init.normal_(self.beam_u2[name].weight, std=0.02)
                    nn.init.normal_(self.beam_out[name].weight, std=1e-3)
            # P3.3: Learnable gate on depth-14 frozen next-token embedding skip + exact prior token-pair tracking
            self.d14_frozen_gate = Projection(width, 1, start=0.50)
            self.W_tok1_write = nn.ModuleList(nn.Linear(width, TRK_DIM, bias=False) for _ in (1, 2))
            self.W_tok2_write = nn.ModuleList(nn.Linear(width, TRK_DIM, bias=False) for _ in (1, 2))
            self.W_tok1_read = nn.ModuleList(nn.Linear(width, TRK_DIM, bias=False) for _ in (1, 2))
            self.W_tok2_read = nn.ModuleList(nn.Linear(width, TRK_DIM, bias=False) for _ in (1, 2))
            with torch.no_grad():
                for lin in (*self.W_tok1_write, *self.W_tok2_write, *self.W_tok1_read, *self.W_tok2_read):
                    nn.init.normal_(lin.weight, std=0.02)
            # Freeze superseded continuous r_scaled tracking weights so no dead trainable params remain
            for p in (*self.W_trk_write.parameters(), *self.W_trk_read.parameters()):
                p.requires_grad_(False)
        if self.facet_rank > 0:
            # Per-Ray Nested Facet-Tensor Solver (r=4): stores (v otimes z, z otimes z) per ray,
            # unmixing colliding same-key writes via an unrolled 4x4 Gershgorin-SPD solve on read.
            r = self.facet_rank
            self.facet_write = nn.ModuleList(nn.Linear(width, r) for _ in DEPTHS)
            self.facet_read = nn.ModuleDict({name: nn.Linear(width, r) for name in LANDINGS})
            self.facet_read_b2 = (
                nn.ModuleDict({name: nn.Linear(width, r) for name in LANDINGS}) if self.p3_qo_multibeam else None
            )
            # softplus(-2.25) ~= 0.10; hard clamped >= 0.05 in _unmix_facet to prevent N=100 ill-conditioning
            self.facet_eps = nn.ParameterDict({name: nn.Parameter(torch.tensor(-2.25)) for name in LANDINGS})
            e0 = torch.zeros(r)
            e0[0] = 1.0
            with torch.no_grad():
                projs = [*self.facet_write, *self.facet_read.values()]
                if self.facet_read_b2 is not None:
                    projs.extend(self.facet_read_b2.values())
                for lin in projs:
                    nn.init.normal_(lin.weight, std=0.05)
                    lin.bias.copy_(e0)
        else:
            self.facet_write = None
            self.facet_read = None
            self.facet_read_b2 = None
            self.facet_eps = None

    def _make_qo_hook(self, layer_key: str, src_depth: int, *, is_q: bool):
        def hook(_mod, _args, out):
            if self.delivery is None:
                return out
            qo = self._qo_state
            if qo is None or src_depth not in qo:
                return out
            s = qo[src_depth]
            down = self.qo_q_down[layer_key] if is_q else self.qo_o_down[layer_key]
            up = self.qo_q_up[layer_key] if is_q else self.qo_o_up[layer_key]
            delta = up(F.silu(down(s)))
            scale = 1.4826 * out.detach().float().abs().median(-1, keepdim=True).values
            return out + (delta * scale).to(out.dtype)
        return hook

    @torch.no_grad()
    def _bare_host_surprisal(self, last_prev: torch.Tensor, target_ids: torch.Tensor, valid=None) -> torch.Tensor:
        """G7-clean bare-host surprisal (-log p_host(tok_{t+1}) / 10).clamp(0, 2), chunked for low peak VRAM."""
        orig_shape = target_ids.shape
        flat_h = last_prev.reshape(-1, last_prev.shape[-1])
        flat_t = target_ids.reshape(-1)
        n_tok = flat_t.shape[0]
        ce_parts = []
        cap = getattr(self.host.config, "final_logit_softcapping", None)
        for s0 in range(0, n_tok, 256):
            s1 = min(s0 + 256, n_tok)
            logits = self.host.lm_head(flat_h[s0:s1]).float()
            if cap is not None:
                logits = (logits / cap).tanh() * cap
            ce_parts.append(F.cross_entropy(logits, flat_t[s0:s1], reduction="none"))
        surp = (torch.cat(ce_parts, dim=0).reshape(*orig_shape, 1) / 10.0).clamp(0.0, 2.0)
        if valid is not None:
            surp = surp * valid[..., None].to(surp.dtype)
        return surp

    @property
    def taylor_feature_width(self) -> int:
        return variant_feature_width(self.kernel_mode, groups=self.taylor_groups)

    @property
    def board_value_width(self) -> int:
        if self.facet_rank > 0:
            return self.value_width * self.facet_rank + self.facet_rank * self.facet_rank
        return self.value_width

    @staticmethod
    def _solve_4x4_spd(A: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Exact unrolled 4x4 Cholesky + triangular solve (vectorized elementwise ops for fast MPS/CUDA)."""
        l00 = A[..., 0, 0].clamp_min(1e-12).sqrt()
        l10 = A[..., 1, 0] / l00
        l20 = A[..., 2, 0] / l00
        l30 = A[..., 3, 0] / l00
        l11 = (A[..., 1, 1] - l10 * l10).clamp_min(1e-12).sqrt()
        l21 = (A[..., 2, 1] - l20 * l10) / l11
        l31 = (A[..., 3, 1] - l30 * l10) / l11
        l22 = (A[..., 2, 2] - l20 * l20 - l21 * l21).clamp_min(1e-12).sqrt()
        l32 = (A[..., 3, 2] - l30 * l20 - l31 * l21) / l22
        l33 = (A[..., 3, 3] - l30 * l30 - l31 * l31 - l32 * l32).clamp_min(1e-12).sqrt()
        y0 = p[..., 0] / l00
        y1 = (p[..., 1] - l10 * y0) / l11
        y2 = (p[..., 2] - l20 * y0 - l21 * y1) / l22
        y3 = (p[..., 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
        x3 = y3 / l33
        x2 = (y2 - l32 * x3) / l22
        x1 = (y1 - l21 * x2 - l31 * x3) / l11
        x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
        return torch.stack((x0, x1, x2, x3), dim=-1)

    def _pack_facet_value(self, d_i: int, v_d: torch.Tensor, norm_last: torch.Tensor, v_gate: torch.Tensor | None):
        z_d = F.normalize(self.facet_write[d_i](norm_last), dim=-1, eps=1e-6)  # (..., r)
        vz = (v_d.unsqueeze(-1) * z_d.unsqueeze(-2)).flatten(-2)  # (..., vw * r)
        zz = (z_d.unsqueeze(-1) * z_d.unsqueeze(-2)).flatten(-2)  # (..., r * r)
        if v_gate is not None:
            zz = zz * v_gate
        return torch.cat((vz, zz), dim=-1)

    def _unmix_facet(self, hidden: torch.Tensor, name: str, packed: torch.Tensor, *, beam: int = 1) -> torch.Tensor:
        vw, r = self.value_width, self.facet_rank
        M_q = packed[..., : vw * r].float().view(*packed.shape[:-1], vw, r)
        N_q = packed[..., vw * r :].float().view(*packed.shape[:-1], r, r)
        N_sym = 0.5 * (N_q + N_q.mT)
        diag = N_sym.diagonal(dim1=-2, dim2=-1)
        off_l1 = N_sym.abs().sum(dim=-1) - diag.abs()
        eps = F.softplus(self.facet_eps[name]).clamp_min(0.05)
        shift = (eps - (diag - off_l1).amin(dim=-1, keepdim=True)).clamp_min(eps)
        eye = torch.eye(r, dtype=N_sym.dtype, device=N_sym.device)
        N_psd = N_sym + shift[..., None] * eye
        norm_h = F.rms_norm(hidden.float(), (hidden.shape[-1],), eps=1e-6)
        proj = self.facet_read_b2[name] if (beam == 2 and self.facet_read_b2 is not None) else self.facet_read[name]
        p_q = F.normalize(proj(norm_h), dim=-1, eps=1e-6)
        coef = self._solve_4x4_spd(N_psd, p_q)
        ray_occ = diag.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        return (ray_occ * (M_q @ coef.unsqueeze(-1)).squeeze(-1)).to(packed.dtype)

    @property
    def _need_hit(self) -> bool:
        return self.squelch_mode == "hit_vrms" or self.p1p2_conditioning

    @property
    def _need_vrms(self) -> bool:
        return self.squelch_mode == "hit_vrms" or self.loreft_screen1 or self.p1p2_conditioning

    def geometry(self):
        if not hasattr(self, "kernel_mode"):
            return super().geometry()
        if hasattr(self, "omega") and self.omega.ndim == 3:
            return super().geometry()
        d = self.taylor_feature_width
        return {
            "feature_map": self.kernel_mode,
            "taylor_groups": self.taylor_groups,
            "taylor_head_dim": KEYS // self.taylor_groups,
            "taylor_tau": self.taylor_tau,
            "key_coordinates_per_depth": d,
            "primal_state_bytes_per_depth_fp64": d * (d + self.board_value_width) * 8,
            "depths": list(DEPTHS),
            "value_width": self.value_width,
            "board_value_width": self.board_value_width,
            "facet_rank": self.facet_rank,
            "fixed_ridge": self.fixed_ridge,
            "banded_frob_ridge": list(self.banded_frob_ridge) if self.banded_frob_ridge is not None else None,
            "squelch_mode": self.squelch_mode,
            "null_anchor_gate": self.null_anchor_gate,
            "self_whiten": self.self_whiten,
            "loreft_screen1": self.loreft_screen1,
            "singleton_fix": self.singleton_fix,
            "screen3_multitoken": self.screen3_multitoken,
            "p1p2_conditioning": self.p1p2_conditioning,
            "p3_qo_multibeam": self.p3_qo_multibeam,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def batch_answer_loss(self, requests, target_rows, answer_positions, delivery):
        if not self.screen3_multitoken:
            return super().batch_answer_loss(requests, target_rows, answer_positions, delivery)
        device = self.omega.device
        queries = self.to_device(nn.utils.rnn.pad_sequence(requests, batch_first=True))
        mask = torch.arange(queries.shape[1], device=device) < self.to_device(
            torch.tensor([len(row) for row in requests])
        )[:, None]
        self.delivery = delivery
        try:
            features = self.query_forward(
                self.host.model, queries, mask, attention_mask=mask, use_cache=False
            ).last_hidden_state
        finally:
            self.delivery = None
        rows = torch.arange(len(requests), device=device).repeat_interleave(
            self.to_device(torch.tensor([len(row) for row in target_rows]))
        )
        selected = features[rows, self.to_device(torch.cat(answer_positions))]
        logits = self.host.lm_head(selected).float()
        cap = getattr(self.host.config, "final_logit_softcapping", None)
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        losses = F.cross_entropy(logits, self.to_device(torch.cat(target_rows)), reduction="none")
        return losses.mean()

    def features(self, raw, depth, project, cue=None):
        addr = self.address(raw, project, cue)
        if self.write_addresses:
            return addr
        return dispatch_features(addr, kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau)

    def _depth0_write_features(self, h0, cue=None, *, valid=None):
        addr = self.address(h0, self.write_keys[0], cue)
        if self.screen3_multitoken:
            traces = _causal_ema_traces(h0, valid=valid, decays=self.ema_decays)
            for r, proj in enumerate(self.write_keys_ema0):
                addr = addr + proj(traces.select(-3, r))
        elif self.loreft_screen1:
            prev_h0 = _shift_one(h0, valid=valid)
            addr = addr + self.write_keys_prev0(F.rms_norm(prev_h0.float(), prev_h0.shape[-1:], eps=1e-6))
        if self.write_addresses:
            return addr
        return dispatch_features(addr, kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau)

    def _tracked_write_features(self, h, depth, values_prev, cue=None, *, valid=None, tok1_emb=None, tok2_emb=None):
        addr = self.address(h, self.write_keys[depth], cue)
        if self.p3_qo_multibeam:
            a_trk = self.W_tok1_write[depth - 1](tok1_emb) + self.W_tok2_write[depth - 1](tok2_emb)
        else:
            v_shift = _shift_one(values_prev, valid=valid)
            a_trk = self.W_trk_write[depth - 1](v_shift)
        addr = torch.cat((addr[..., :TRK_OFFSET], addr[..., TRK_OFFSET:] + a_trk), dim=-1)
        if self.write_addresses:
            return addr
        return dispatch_features(addr, kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau)

    def query_forward(self, forward, ids, valid=None, *, lexical_history=None, **kwargs):
        if not self.loreft_screen1 or self.delivery is None:
            return super().query_forward(forward, ids, valid, lexical_history=lexical_history, **kwargs)
        past = kwargs.get("past_key_values")
        use_cache = bool(kwargs.get("use_cache", False))
        is_decode_step = use_cache and past is not None and past.get_seq_length() > 0
        self._depth0_mode = "decode" if is_decode_step else ("prefill" if use_cache else "full")
        self._depth0_valid = valid
        if self.screen3_multitoken:
            self._trk_prev = {}
            if is_decode_step:
                self._decode_trk_next = {}
        if self.p3_qo_multibeam:
            self._qo_state = {}
            with torch.no_grad():
                emb = self.host.get_input_embeddings()(ids).float()
                t1 = F.rms_norm(emb, (emb.shape[-1],), eps=1e-6)
                if valid is not None:
                    t1 = t1 * valid[..., None].to(t1.dtype)
            if is_decode_step:
                if self._prefill_last_tok:
                    self._decode_last_tok = torch.cat(self._prefill_last_tok, dim=0)
                    self._prefill_last_tok = []
                t2 = self._decode_last_tok
                if valid is not None and t2 is not None:
                    t2 = t2 * valid[..., None].to(t2.dtype)
                self._decode_last_tok = t1.detach()
            else:
                t2 = _shift_one(t1, valid=valid)
                if self._depth0_mode == "prefill":
                    buf = self._prefill_last_tok
                    if buf is None:
                        buf = []
                        self._prefill_last_tok = buf
                    buf.append(t1[:, -1:, :].detach())
            self._q_tok1_emb = t1
            self._q_tok2_emb = t2
        try:
            return super().query_forward(forward, ids, valid, lexical_history=lexical_history, **kwargs)
        finally:
            if self.screen3_multitoken and is_decode_step and self._decode_trk_next:
                self._decode_trk = dict(self._decode_trk_next)
            self._depth0_mode = None
            self._depth0_valid = None
            self._trk_prev = None
            self._decode_trk_next = None
            self._qo_state = None
            self._q_tok1_emb = None
            self._q_tok2_emb = None

    @torch.no_grad()
    def cached_decode(self, requests, *, output_limit, prefill_size=None):
        if not self.loreft_screen1:
            return super().cached_decode(requests, output_limit=output_limit, prefill_size=prefill_size)
        self._prefill_last_h0 = []
        self._decode_last_h0 = None
        if self.screen3_multitoken:
            self._prefill_ema0 = []
            self._decode_ema0 = None
            self._prefill_trk = {0: [], 1: []}
            self._decode_trk = None
            self._decode_trk_next = None
        if self.p3_qo_multibeam:
            self._prefill_last_tok = []
            self._decode_last_tok = None
        try:
            return super().cached_decode(requests, output_limit=output_limit, prefill_size=prefill_size)
        finally:
            self._prefill_last_h0 = None
            self._decode_last_h0 = None
            self._prefill_ema0 = None
            self._decode_ema0 = None
            self._prefill_trk = None
            self._decode_trk = None
            self._decode_trk_next = None
            self._prefill_last_tok = None
            self._decode_last_tok = None

    def writer_values(self, tokens):
        ids = self.omega.new_tensor(tokens, dtype=torch.long)
        with torch.no_grad():
            self.capture = {}
            try:
                last_full = self.host.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
                final = last_full[1:]
                hidden = [self.capture[i][0, :-1] for i in range(len(DEPTHS))]
            finally:
                self.capture = None
            if self.loreft_screen1:
                frozen_full = self.host.get_input_embeddings()(ids[1:]).float()
            else:
                frozen = self.host.get_input_embeddings()(ids[1:])[..., :self.value_width].float()
            surp = self._bare_host_surprisal(last_full[:-1], ids[1:]) if self.p1p2_conditioning else None
            if self.p3_qo_multibeam:
                w_emb = self.host.get_input_embeddings()(ids[:-1]).float()
                tok1_emb = F.rms_norm(w_emb, (w_emb.shape[-1],), eps=1e-6)
                tok2_emb = _shift_one(tok1_emb)
            else:
                tok1_emb = tok2_emb = None
        if self.loreft_screen1:
            frozen = self.write_val_proj(frozen_full)
        final = F.rms_norm(final.float(), final.shape[-1:], eps=1e-6)
        cue = self.lexical_cue(ids[:-1])
        if self.p1p2_conditioning:
            gates = torch.stack([
                (gate(final) + s_proj(surp)).sigmoid().squeeze(-1)
                for gate, s_proj in zip(self.write_gates, self.write_surp_proj, strict=True)
            ])
        else:
            gates = torch.stack([gate(final).sigmoid().squeeze(-1) for gate in self.write_gates])
        d14_fg = self.d14_frozen_gate(final).sigmoid() if self.p3_qo_multibeam else None
        val_rows = []
        v_gates = []
        for d_i, model in enumerate(self.residuals):
            f_term = frozen * d14_fg if (d14_fg is not None and d_i == len(DEPTHS) - 1) else frozen
            v_d = f_term + model(final)
            v_gate = None
            if self.value_gates is not None:
                v_gate = self.value_gates[d_i](final).sigmoid()
                v_d = v_d * v_gate
            val_rows.append(v_d)
            v_gates.append(v_gate)
        values = torch.stack(val_rows)
        keys = torch.stack([
            self._depth0_write_features(h, cue)
            if i == 0
            else (
                self._tracked_write_features(h, i, values[i - 1], cue, tok1_emb=tok1_emb, tok2_emb=tok2_emb)
                if self.screen3_multitoken
                else self.features(h, i, self.write_keys[i], cue)
            )
            for i, h in enumerate(hidden)
        ])
        if self.facet_rank > 0:
            values = torch.stack([
                self._pack_facet_value(d_i, val_rows[d_i], final, v_gates[d_i])
                for d_i in range(len(DEPTHS))
            ])
        return keys, gates, values

    def batch_writer_values(self, streams):
        device = self.omega.device
        inputs = [torch.tensor(stream.ids) for stream in streams]
        lengths = self.to_device(torch.tensor([len(ids) for ids in inputs]))
        ids = self.to_device(nn.utils.rnn.pad_sequence(inputs, batch_first=True))
        positions = torch.arange(ids.shape[1], device=device)
        write_valid = positions[1:] < lengths[:, None]
        self.capture = {}
        try:
            with torch.no_grad():
                last_full = self.host.model(
                    input_ids=ids, attention_mask=positions < lengths[:, None], use_cache=False
                ).last_hidden_state
                last = last_full[:, 1:]
                hidden = [self.capture[i][:, :-1] for i in range(len(DEPTHS))]
                if self.loreft_screen1:
                    frozen_full = self.host.get_input_embeddings()(ids[:, 1:]).float()
                else:
                    frozen = self.host.get_input_embeddings()(ids[:, 1:])[..., :self.value_width].float()
                surp = self._bare_host_surprisal(last_full[:, :-1], ids[:, 1:], valid=write_valid) if self.p1p2_conditioning else None
                if self.p3_qo_multibeam:
                    w_emb = self.host.get_input_embeddings()(ids[:, :-1]).float()
                    tok1_emb = F.rms_norm(w_emb, (w_emb.shape[-1],), eps=1e-6) * write_valid[..., None].to(w_emb.dtype)
                    tok2_emb = _shift_one(tok1_emb, valid=write_valid)
                else:
                    tok1_emb = tok2_emb = None
        finally:
            self.capture = None
        if self.loreft_screen1:
            frozen = self.write_val_proj(frozen_full)
        last = F.rms_norm(last.float(), (last.shape[-1],), eps=1e-6)
        cue = self.lexical_cue(ids[:, :-1], write_valid)
        if self.p1p2_conditioning:
            gate = torch.stack([
                (p(last) + s_proj(surp)).sigmoid()
                for p, s_proj in zip(self.write_gates, self.write_surp_proj, strict=True)
            ], dim=2)
        else:
            gate = torch.stack([p(last).sigmoid() for p in self.write_gates], dim=2)
        d14_fg = self.d14_frozen_gate(last).sigmoid() if self.p3_qo_multibeam else None
        val_rows = []
        v_gates = []
        for d_i, p in enumerate(self.residuals):
            f_term = frozen * d14_fg if (d14_fg is not None and d_i == len(DEPTHS) - 1) else frozen
            v_d = f_term + p(last)
            v_gate = None
            if self.value_gates is not None:
                v_gate = self.value_gates[d_i](last).sigmoid()
                v_d = v_d * v_gate
            val_rows.append(v_d)
            v_gates.append(v_gate)
        value = torch.stack(val_rows, dim=2)
        key = torch.stack([
            self._depth0_write_features(h, cue, valid=write_valid if self.screen3_multitoken else None)
            if i == 0
            else (
                self._tracked_write_features(
                    h, i, value[:, :, i - 1, :], cue, valid=write_valid, tok1_emb=tok1_emb, tok2_emb=tok2_emb
                )
                if self.screen3_multitoken
                else self.features(h, i, self.write_keys[i], cue)
            )
            for i, h in enumerate(hidden)
        ], dim=2)
        if self.facet_rank > 0:
            value = torch.stack([
                self._pack_facet_value(d_i, val_rows[d_i], last, v_gates[d_i])
                for d_i in range(len(DEPTHS))
            ], dim=2)
        return key, gate, value

    def inject_variant(self, hidden, name, value, bound, hit=None, v_rms=None, wiener_snr=None):
        if self.p1p2_conditioning:
            # P2: 3-factor orthogonal abstention (Cholesky leverage p(q) x soft-clamped amplitude x Wiener SNR)
            # driving a vw-dim vector landing gate with exact ZERO-board no-op.
            denom = v_rms + 1e-6
            p = hit.clamp(0.0, 1.0)
            w_snr = wiener_snr.clamp(0.0, 1.0) if wiener_snr is not None else torch.ones_like(value)
            v_n = value.float() / denom
            v_rms_local = torch.sqrt(v_n.square().mean(dim=-1, keepdim=True) + 1e-12)
            # Amplitude-preserving soft clamp: linear for small/moderate ||v_n||, saturates smoothly at RMS 4.0
            r_scaled = (v_n / torch.sqrt(1.0 + (v_rms_local / 4.0).square())) * torch.sqrt(w_snr + 1e-6)
            # Zero identically when value == 0 so ZERO board is bitwise no-op even with nonzero hit_floor
            v_sq_mean = value.float().square().mean(dim=-1, keepdim=True)
            floor_sq = (0.25 * denom).square()
            r_conf_sq = v_sq_mean / (v_sq_mean + floor_sq + 1e-12)
            p_eff = p.clamp_min(self.hit_floor) if self.hit_floor > 0.0 else p
            match_vec = p * v_n.abs() * w_snr
            norm_h = F.rms_norm(hidden.float(), hidden.shape[-1:], eps=1e-6)
            gate_vec = (self.vec_read_gates[name](norm_h) + self.vec_match_gates[name](match_vec)).sigmoid()
            strength = p_eff * (self.floor + (1.0 - self.floor) * gate_vec)
            scale = 1.4826 * hidden.detach().float().abs().median(-1, keepdim=True).values
            if self.screen3_multitoken and not self.p3_qo_multibeam and name in ("0", "7"):
                d_idx = 0 if name == "0" else 1
                mode = self._depth0_mode
                if mode == "decode":
                    self._decode_trk_next[d_idx] = (r_scaled.detach(), (p * r_conf_sq).detach())
                elif self._trk_prev is not None:
                    self._trk_prev[d_idx] = (r_scaled, p * r_conf_sq)
                    if mode == "prefill" and self._prefill_trk is not None:
                        self._prefill_trk[d_idx].append(
                            (r_scaled[:, -1:, :].detach(), (p * r_conf_sq)[:, -1:, :].detach())
                        )
            if self.p3_qo_multibeam and name in ("0", "14") and self._qo_state is not None:
                self._qo_state[0 if name == "0" else 2] = strength * r_scaled
            bias_term = (p * r_conf_sq) * self.read_bias[name] * scale if self.read_bias is not None else 0.0
            if name == "post":
                gate_in = torch.cat((norm_h, match_vec), dim=-1) if self.screen3_multitoken else match_vec
                damp = self.post_erase_gate(gate_in).sigmoid() * (p * r_conf_sq)
                inner = strength * (r_scaled * scale + bias_term - damp * self.post_erase_proj(hidden.float()))
            else:
                inner = strength * (r_scaled * scale + bias_term)
            return hidden + self.read_expand[name](inner).to(hidden.dtype)
        if self.loreft_screen1:
            # Peer-count-invariant local confidence + soft-floored read norm + LoReFT full-width expand
            # + match-gated "post" subspace erasure (exact mathematical no-op when value == 0).
            denom = v_rms + 1e-6
            match = value.abs() / denom
            norm_h = F.rms_norm(hidden.float(), hidden.shape[-1:], eps=1e-6)
            gate = (self.read_gates[name](norm_h) + self.match_gates[name](match)).sigmoid()
            strength = self.floor + (1.0 - self.floor) * gate
            v_sq_mean = value.float().square().mean(dim=-1, keepdim=True)
            floor_sq = (0.25 * denom).square()
            soft_rms = torch.sqrt(v_sq_mean + floor_sq + 1e-12)
            r_scaled = value.float() / soft_rms
            scale = 1.4826 * hidden.detach().float().abs().median(-1, keepdim=True).values
            # r_conf_sq == 0 identically when value == 0 -> guarantees ZERO-board exact no-op
            r_conf_sq = v_sq_mean / (v_sq_mean + floor_sq + 1e-12)
            if self.screen3_multitoken and not self.p3_qo_multibeam and name in ("0", "7"):
                d_idx = 0 if name == "0" else 1
                mode = self._depth0_mode
                if mode == "decode":
                    self._decode_trk_next[d_idx] = (r_scaled.detach(), r_conf_sq.detach())
                elif self._trk_prev is not None:
                    self._trk_prev[d_idx] = (r_scaled, r_conf_sq)
                    if mode == "prefill" and self._prefill_trk is not None:
                        self._prefill_trk[d_idx].append(
                            (r_scaled[:, -1:, :].detach(), r_conf_sq[:, -1:, :].detach())
                        )
            if self.p3_qo_multibeam and name in ("0", "14") and self._qo_state is not None:
                self._qo_state[0 if name == "0" else 2] = strength * r_scaled
            bias_term = r_conf_sq * self.read_bias[name] * scale if self.read_bias is not None else 0.0
            if name == "post":
                gate_in = torch.cat((norm_h, match), dim=-1) if self.screen3_multitoken else match
                damp = self.post_erase_gate(gate_in).sigmoid() * r_conf_sq
                inner = strength * (r_scaled * scale + bias_term - damp * self.post_erase_proj(hidden.float()))
            else:
                inner = strength * (r_scaled * scale + bias_term)
            return hidden + self.read_expand[name](inner).to(hidden.dtype)
        if self.squelch_mode != "hit_vrms":
            return self.inject(hidden, name, value, bound)
        denom = v_rms + 1e-6
        p = hit.clamp(0.0, 1.0)
        match = p * value.abs() / denom
        norm_h = F.rms_norm(hidden.float(), hidden.shape[-1:], eps=1e-6)
        gate = (self.read_gates[name](norm_h) + self.match_gates[name](match)).sigmoid()
        soft_rms = torch.sqrt(value.float().square().mean(dim=-1, keepdim=True) + (0.25 * denom).square() + 1e-12)
        r_scaled = value.float() / soft_rms
        hit_eff = p.clamp_min(self.hit_floor) if self.hit_floor > 0.0 else p
        strength = hit_eff * (self.floor + (1.0 - self.floor) * gate)
        scale = 1.4826 * hidden.detach().float().abs().median(-1, keepdim=True).values
        return hidden + F.pad(strength * r_scaled * scale, (0, hidden.shape[-1] - self.value_width)).to(hidden.dtype)

    def read(self, hidden, name, depth):
        project = (self.read_keys["0"] if self.loreft_screen1 else self.write_keys[0]) if name == "0" else self.read_keys[name]
        delivery, cue = self.delivery, self.query_cue
        if self.loreft_screen1 and name == "0":
            mode = self._depth0_mode
            valid = self._depth0_valid
            if self.screen3_multitoken:
                if mode == "decode":
                    if self._prefill_ema0:
                        self._decode_ema0 = torch.cat(self._prefill_ema0, dim=0)
                        self._prefill_ema0 = []
                    if self._prefill_trk is not None and (self._prefill_trk[0] or self._prefill_trk[1]):
                        self._decode_trk = {
                            d: (
                                torch.cat([x[0] for x in pairs], dim=0),
                                torch.cat([x[1] for x in pairs], dim=0),
                            )
                            for d, pairs in self._prefill_trk.items()
                        }
                        self._prefill_trk = {0: [], 1: []}
                    ema_cur = self._decode_ema0  # (B, R, W)
                    x_cur = F.rms_norm(hidden.float()[:, -1, :], (hidden.shape[-1],), eps=1e-6)
                    if valid is not None:
                        x_cur = x_cur * valid[:, -1:].to(x_cur.dtype)
                    rho = x_cur.new_tensor(self.ema_decays).view(1, len(self.ema_decays), 1)
                    self._decode_ema0 = rho * ema_cur + (1.0 - rho) * x_cur.unsqueeze(1)
                    ema_offset = sum(
                        proj(ema_cur[:, r, :]).unsqueeze(1) for r, proj in enumerate(self.read_keys_ema0)
                    )
                    def q_addr_fn(h, eo=ema_offset, pr=project, cq=cue):
                        return self.address(h, pr, cq) + eo
                elif mode == "prefill":
                    traces, carry = _causal_ema_traces(hidden, valid=valid, decays=self.ema_decays, return_carry=True)
                    buf = self._prefill_ema0
                    if buf is None:
                        buf = []
                        self._prefill_ema0 = buf
                    buf.append(carry.detach())
                    ema_offset = sum(proj(traces[:, r]) for r, proj in enumerate(self.read_keys_ema0))
                    def q_addr_fn(h, eo=ema_offset, pr=project, cq=cue):
                        return self.address(h, pr, cq) + eo
                else:
                    def q_addr_fn(h, vm=valid, pr=project, cq=cue):
                        traces = _causal_ema_traces(h, valid=vm, decays=self.ema_decays)
                        addr = self.address(h, pr, cq)
                        for r, proj in enumerate(self.read_keys_ema0):
                            addr = addr + proj(traces.select(-3, r))
                        return addr
            elif mode == "decode":
                if self._prefill_last_h0:
                    self._decode_last_h0 = torch.cat(self._prefill_last_h0, dim=0)
                    self._prefill_last_h0 = []
                prev_fixed = self._decode_last_h0
                self._decode_last_h0 = hidden.detach()
                def q_addr_fn(h, pf=prev_fixed, pr=project, cq=cue):
                    return self.address(h, pr, cq) + self.read_keys_prev0(
                        F.rms_norm(pf.float(), pf.shape[-1:], eps=1e-6)
                    )
            else:
                if mode == "prefill":
                    buf = self._prefill_last_h0
                    if buf is None:
                        buf = []
                        self._prefill_last_h0 = buf
                    buf.append(hidden[:, -1:, :].detach())
                prev_mask = None if valid is None else F.pad(valid[:, :-1], (1, 0))[..., None]
                def q_addr_fn(h, pm=prev_mask, pr=project, cq=cue):
                    prev = F.pad(h[:, :-1], (0, 0, 1, 0))
                    if pm is not None:
                        prev = prev * pm.to(prev.dtype)
                    return self.address(h, pr, cq) + self.read_keys_prev0(
                        F.rms_norm(prev.float(), prev.shape[-1:], eps=1e-6)
                    )
        elif self.screen3_multitoken and depth in (1, 2):
            prev_d = depth - 1
            if self.p3_qo_multibeam:
                t1 = self._q_tok1_emb
                t2 = self._q_tok2_emb
                q_trk = self.W_tok1_read[prev_d](t1) + (self.W_tok2_read[prev_d](t2) if t2 is not None else 0.0)
            else:
                mode = self._depth0_mode
                valid = self._depth0_valid
                if mode == "decode":
                    r_prev, c_prev = self._decode_trk[prev_d]
                    if valid is not None:
                        v_step = valid[:, -1:, None].to(r_prev.dtype)
                        r_prev = r_prev * v_step
                        c_prev = c_prev * v_step
                    q_trk = c_prev * self.W_trk_read[prev_d](r_prev)
                else:
                    r_prev, c_prev = self._trk_prev[prev_d]
                    r_shift = _shift_one(r_prev, valid=valid)
                    c_shift = _shift_one(c_prev, valid=valid)
                    q_trk = c_shift * self.W_trk_read[prev_d](r_shift)
            def q_addr_fn(h, qt=q_trk, pr=project, cq=cue):
                a = self.address(h, pr, cq)
                return torch.cat((a[..., :TRK_OFFSET], a[..., TRK_OFFSET:] + qt), dim=-1)
        else:
            def q_addr_fn(h, pr=project, cq=cue):
                return self.address(h, pr, cq)

        q_addr_b2_fn = (lambda h, pr=self.read_keys_b2[name], cq=cue: self.address(h, pr, cq)) if self.p3_qo_multibeam else None
        ret_w = self._need_wiener
        wiener_snr = None
        value2 = None
        if isinstance(delivery, VariantPrimalDelivery):
            out_r = delivery.read_full(depth, q_addr_fn(hidden), return_wiener=True) if ret_w else delivery.read_full(depth, q_addr_fn(hidden))
            if ret_w:
                value, bound, hit, v_rms, wiener_snr = out_r
            else:
                value, bound, hit, v_rms = out_r
            if q_addr_b2_fn is not None:
                value2 = delivery.read_full(depth, q_addr_b2_fn(hidden))[0]
        elif isinstance(delivery.board, VariantSolvedBoard):
            if ret_w or q_addr_b2_fn is not None:
                out_r = delivery.board.read_rows(
                    depth, hidden, q_addr_fn, return_wiener=ret_w, query_address_fn_b2=q_addr_b2_fn,
                )
            else:
                out_r = delivery.board.read_rows(depth, hidden, q_addr_fn)
            if q_addr_b2_fn is not None:
                if ret_w:
                    value, value2, bound, hit, v_rms, wiener_snr = out_r
                else:
                    value, value2, bound, hit, v_rms = out_r
            elif ret_w:
                value, bound, hit, v_rms, wiener_snr = out_r
            else:
                value, bound, hit, v_rms = out_r
        elif isinstance(delivery.board, VariantDualBoard):
            def read_board(h):
                return delivery.board.read_full(depth, q_addr_fn(h), delivery.indices, return_wiener=True) if ret_w else delivery.board.read_full(depth, q_addr_fn(h), delivery.indices)
            out_r = (
                checkpoint(read_board, hidden, use_reentrant=False, preserve_rng_state=False)
                if torch.is_grad_enabled() else read_board(hidden)
            )
            if ret_w:
                value, bound, hit, v_rms, wiener_snr = out_r
            else:
                value, bound, hit, v_rms = out_r
            if q_addr_b2_fn is not None:
                def read_board2(h):
                    return delivery.board.read_full(depth, q_addr_b2_fn(h), delivery.indices)[0]
                value2 = (
                    checkpoint(read_board2, hidden, use_reentrant=False, preserve_rng_state=False)
                    if torch.is_grad_enabled() else read_board2(hidden)
                )
        else:
            return super().read(hidden, name, depth)

        if self.facet_rank > 0:
            value = self._unmix_facet(hidden, name, value, beam=1)
            if value2 is not None:
                value2 = self._unmix_facet(hidden, name, value2, beam=2)
            if v_rms is not None:
                v_rms = v_rms * math.sqrt(self.board_value_width / self.value_width)
            if wiener_snr is not None:
                vw, r = self.value_width, self.facet_rank
                wiener_snr = wiener_snr[..., : vw * r].view(*wiener_snr.shape[:-1], vw, r).mean(dim=-1)

        if value2 is not None:
            denom = v_rms + 1e-6
            bi = self.beam_out[name](
                self.beam_u1[name](value.float() / denom) * self.beam_u2[name](value2.float() / denom)
            ) * denom
            value = value + (self.beam2_scale[name] * value2 + bi).to(value.dtype)
        if wiener_snr is not None:
            return self.inject_variant(hidden, name, value, bound, hit, v_rms, wiener_snr)
        return self.inject_variant(hidden, name, value, bound, hit, v_rms)

    @property
    def _need_wiener(self) -> bool:
        return bool(getattr(self, "p1p2_conditioning", False))

    @property
    def _banded_frob_ridge(self) -> tuple[float, float] | None:
        return getattr(self, "banded_frob_ridge", None)

    def _primal_prefix(self, state, ticks):
        ends, rows = prefix_ends(state, ticks)
        return VariantPrimalPrefix(
            state, tuple(ends[i] for i in rows),
            kernel_mode=self.kernel_mode,
            groups=self.taylor_groups,
            tau=self.taylor_tau,
            fixed_ridge=self.fixed_ridge,
            banded_frob_ridge=self._banded_frob_ridge,
            need_hit=self._need_hit,
            need_vrms=self._need_vrms,
            need_wiener=self._need_wiener,
            content_weighted_vrms=self.singleton_fix,
        )

    def _augment_self_whiten(self, stream, state: CausalWrites, block=None):
        """Append requester's own writes with zero values so G_d whitens self-framing boilerplate."""
        if not self.self_whiten:
            return state
        if block is None:
            self.write_addresses = True
            try:
                k, g, v = self.writer_values(stream.ids)
            finally:
                self.write_addresses = False
            block = (k, g, torch.zeros_like(v))
        else:
            block = (block[0], block[1], torch.zeros_like(block[2]))
        own_ticks = list(stream.ticks[1:])
        all_ticks = list(state.ticks) + own_ticks
        order = sorted(range(len(all_ticks)), key=all_ticks.__getitem__)
        key = torch.cat((state.features, block[0]), dim=1)
        gate = torch.cat((state.gates, block[1]), dim=1)
        val = torch.cat((state.values, block[2]), dim=1)
        idx = host_tensor(order, key.device) if self.spd_solve else key.new_tensor(order, dtype=torch.long)
        return CausalWrites(tuple(all_ticks[i] for i in order), key[:, idx], val[:, idx], gate[:, idx])

    def logits(self, ids, ticks, state=None):
        tokens = self.omega.new_tensor(ids, dtype=torch.long)[None]
        if state is None:
            self.delivery = None
        elif self._use_primal(state):
            self.delivery = VariantPrimalDelivery((self._primal_prefix(state, ticks),))
        else:
            self.delivery = variant_joined(
                [variant_prefix_tables(
                    state, ticks,
                    kernel_mode=self.kernel_mode,
                    groups=self.taylor_groups,
                    tau=self.taylor_tau,
                    fixed_ridge=self.fixed_ridge,
                    banded_frob_ridge=self._banded_frob_ridge,
                    need_hit=self._need_hit,
                    need_vrms=self._need_vrms,
                    need_wiener=self._need_wiener,
                    content_weighted_vrms=self.singleton_fix,
                    spd=self.spd_solve,
                )],
                len(ticks),
                spd=self.spd_solve,
            )
        try:
            return self.query_forward(self.host, tokens, use_cache=False).logits[0].float()
        finally:
            self.delivery = None

    def _taylor_loss_from_writes(self, examples, streams, key, gate, value, *, output_limit):
        blocks = {
            id(stream): (
                key[i, :stream.write_count].transpose(0, 1),
                gate[i, :stream.write_count].squeeze(-1).transpose(0, 1),
                value[i, :stream.write_count].transpose(0, 1),
            )
            for i, stream in enumerate(streams)
        }
        requests, targets, positions, states, clocks = [], [], [], [], []
        for group, jobs in examples:
            finish = self.finish(group)
            all_requesters = {j.requester for j in jobs}
            for job in jobs:
                stream = group[job.requester]
                target = (*self.tokenizer.encode(job.answer, add_special_tokens=False), self.tokenizer.eos_token_id)
                if len(target) > output_limit:
                    raise ValueError("answer exceeds the registered output limit")
                drop_other_req = (
                    self.training
                    and self.singleton_fix
                    and len(all_requesters) > 1
                    and len(all_requesters) < len(group)
                    and bool(torch.rand((), device=self.omega.device).item() < 0.5)
                )
                if drop_other_req:
                    peers = tuple(peer for i, peer in enumerate(group) if i not in all_requesters)
                else:
                    peers = tuple(peer for i, peer in enumerate(group) if i != job.requester)
                state = merge_writes(peers, [blocks[id(peer)] for peer in peers], spd=self.spd_solve)
                if self.self_whiten:
                    state = self._augment_self_whiten(stream, state, blocks[id(stream)])
                ticks = (*stream.ticks[:-1], *((finish,) * len(target)))
                states.append(state)
                clocks.append(ticks)
                requests.append(torch.tensor((*stream.ids, *target[:-1])))
                targets.append(torch.tensor(target))
                positions.append(torch.arange(len(stream.ids) - 1, len(stream.ids) - 1 + len(target)))

        width = max(map(len, requests))
        if self.solve_on_read and not any(self._use_primal(s) for s in states):
            deliveries = [(state, *prefix_ends(state, ticks)) for state, ticks in zip(states, clocks, strict=True)]
            delivery = variant_solved_delivery(
                deliveries, width, self.omega.device,
                kernel_mode=self.kernel_mode,
                groups=self.taylor_groups,
                tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge,
                banded_frob_ridge=self._banded_frob_ridge,
                need_hit=self._need_hit,
                need_vrms=self._need_vrms,
                need_wiener=self._need_wiener,
                content_weighted_vrms=self.singleton_fix,
                keep_intermediates=self.keep_intermediates,
            )
        elif any(self._use_primal(s) for s in states):
            delivery = VariantPrimalDelivery(tuple(
                self._primal_prefix(state, ticks).sized(width)
                for state, ticks in zip(states, clocks, strict=True)
            ))
        else:
            deliveries = [
                variant_prefix_tables(
                    state, ticks,
                    kernel_mode=self.kernel_mode,
                    groups=self.taylor_groups,
                    tau=self.taylor_tau,
                    fixed_ridge=self.fixed_ridge,
                    banded_frob_ridge=self._banded_frob_ridge,
                    need_hit=self._need_hit,
                    need_vrms=self._need_vrms,
                    need_wiener=self._need_wiener,
                    content_weighted_vrms=self.singleton_fix,
                    spd=self.spd_solve,
                )
                for state, ticks in zip(states, clocks, strict=True)
            ]
            delivery = variant_joined(deliveries, width, spd=self.spd_solve)
        return self.batch_answer_loss(requests, targets, positions, delivery)

    def decode_tables(self, requests):
        pinned = self.wide_eval_prefill is not None
        active = [(stream, finish, state) for stream, finish, state in requests if state is not None]
        if self.self_whiten:
            active = [(stream, finish, self._augment_self_whiten(stream, state)) for stream, finish, state in active]
        if any(self._use_primal(state) for _, _, state in active):
            return [self._primal_prefix(state, (*stream.ticks[:-1], finish)) for stream, finish, state in active]
        tables = [
            variant_prefix_tables(
                state, (*stream.ticks[:-1], finish),
                kernel_mode=self.kernel_mode,
                groups=self.taylor_groups,
                tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge,
                banded_frob_ridge=self._banded_frob_ridge,
                need_hit=self._need_hit,
                need_vrms=self._need_vrms,
                need_wiener=self._need_wiener,
                content_weighted_vrms=self.singleton_fix,
                spd=self.spd_solve,
                pinned=pinned,
            )
            for stream, finish, state in active
        ]
        if pinned:
            self.count_decode(tables=len(tables))
        return tables

    def cached_deliveries(self, tables, width):
        if isinstance(tables[0], VariantPrimalPrefix):
            return (
                VariantPrimalDelivery(tuple(row.sized(width, left=True) for row in tables)),
                VariantPrimalDelivery(tuple(row.last() for row in tables)),
            )
        full = variant_joined(tables, width, left=True, spd=self.wide_eval_prefill is not None)
        last = full.indices[:, -1]
        return full, Delivery(full.board[last], torch.arange(len(last), device=last.device)[:, None])

    def merge_deliveries(self, deliveries):
        if len(deliveries) == 1:
            return deliveries[0]
        if isinstance(deliveries[0], VariantPrimalDelivery):
            return VariantPrimalDelivery(tuple(row for d in deliveries for row in d.rows))
        board = VariantDualBoard.join_variant([d.board for d in deliveries])
        return Delivery(board, torch.arange(1, len(board), device=board.rows.device)[:, None])

    def recompute_delivery(self, tables, active, length):
        if isinstance(tables[0], VariantPrimalPrefix):
            return VariantPrimalDelivery(tuple(tables[i].sized(length) for i in active))
        return variant_joined([tables[i] for i in active], length)


# ---------------------------------------------------------------------------
# Wilder Bet 1: Multi-Bank Content-Routed Primal Boards (M banks over 16 groups)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiBankPrimalPrefix:
    """Explicit O(1) primal reads over M independent content-routed banks."""

    writes: object  # CausalWrites with features (D, W, 256), values (D, W, V), gates (D, M, W)
    ends: tuple[int, ...]
    num_banks: int = 4
    groups: int = TAYLOR_GROUPS
    fixed_ridge: float | None = 0.05
    cache: dict = field(default_factory=dict, compare=False)

    def read_full(self, depth: int, query_addr: torch.Tensor):
        M = self.num_banks
        g_per_bank = self.groups // M
        addr_w = KEYS // M
        d_bank = g_per_bank * (addr_w // g_per_bank + (addr_w // g_per_bank) * (addr_w // g_per_bank + 1) // 2)
        writes = self.writes
        addr = writes.features[depth]  # (W, 256)
        gates = writes.gates[depth]    # (M, W)
        values = writes.values[depth]  # (W, V)
        gram = addr.new_zeros((M, d_bank, d_bank), dtype=torch.float64)
        moment = addr.new_zeros((M, d_bank, values.shape[-1]), dtype=torch.float64)
        mass = addr.new_zeros((M,), dtype=torch.float64)
        v_energy = addr.new_zeros((M,), dtype=torch.float64)
        final_cache = self.cache.setdefault(depth, {})
        prev_end = 0
        out_vals, out_norms, out_hits, out_vrms = [], [], [], []
        idx = 0
        n_tok = len(self.ends)
        while idx < n_tok:
            end = self.ends[idx]
            stop = idx + 1
            while stop < n_tok and self.ends[stop] == end:
                stop += 1
            count = stop - idx
            if end == 0:
                out_vals.append(query_addr.new_zeros((count, values.shape[-1])))
                out_norms.append(query_addr.new_zeros((count, 1)))
                out_hits.append(query_addr.new_zeros((count, 1)))
                out_vrms.append(query_addr.new_zeros((count, 1)))
            else:
                cached = final_cache.get(end) if end == self.ends[-1] else None
                if cached is None:
                    if end > prev_end:
                        a_seg = addr[prev_end:end].double().reshape(-1, M, addr_w).transpose(0, 1)  # (M, seg, addr_w)
                        g_seg = gates[:, prev_end:end].double()  # (M, seg)
                        v_seg = values[prev_end:end].double()    # (seg, V)
                        phi = multipole_features(a_seg, groups=g_per_bank)  # (M, seg, d_bank)
                        weighted = phi.mT * g_seg[:, None, :]
                        gram = gram + weighted @ phi
                        moment = moment + weighted @ v_seg[None]
                        mass = mass + g_seg.sum(dim=-1)
                        v_energy = v_energy + (g_seg * v_seg.square().mean(dim=-1)[None]).sum(dim=-1)
                        prev_end = end
                    solved = variant_primal_solve(
                        gram, moment, mass, v_energy,
                        fixed_ridge=self.fixed_ridge, ridge_width=KEYS // M,
                    )
                    if end == self.ends[-1]:
                        final_cache[end] = solved
                else:
                    solved = cached
                table, norm, factor, ridge, v_rms = solved  # leading dim M
                q_seg = query_addr[idx:stop].double().reshape(count, M, addr_w).transpose(0, 1)  # (M, count, addr_w)
                q_phi = multipole_features(q_seg, groups=g_per_bank)  # (M, count, d_bank)
                r_m = (q_phi @ table).transpose(0, 1)  # (count, M, V)
                z = torch.linalg.solve_triangular(factor, q_phi.mT, upper=False)  # (M, d_bank, count)
                hit_m = (q_phi.square().sum(dim=-1) - ridge[:, None] * z.square().sum(dim=1)).clamp(0.0, 1.0)
                hit_m = hit_m.transpose(0, 1)  # (count, M)
                w_m = hit_m / (hit_m.sum(dim=-1, keepdim=True) + 1e-6)  # (count, M)
                r = (w_m[..., None] * r_m).sum(dim=-2)
                out_vals.append(r.to(query_addr.dtype))
                out_norms.append((w_m * norm[None, :]).sum(dim=-1, keepdim=True).to(query_addr.dtype))
                out_hits.append(hit_m.max(dim=-1, keepdim=True).values.to(query_addr.dtype))
                out_vrms.append((w_m * v_rms[None, :]).sum(dim=-1, keepdim=True).to(query_addr.dtype))
            idx = stop
        return torch.cat(out_vals), torch.cat(out_norms), torch.cat(out_hits), torch.cat(out_vrms)

    def sized(self, width: int, *, left: bool = False):
        if left:
            ends = (0,) * (width - len(self.ends)) + self.ends
        else:
            ends = self.ends + (self.ends[-1],) * (width - len(self.ends))
        return MultiBankPrimalPrefix(self.writes, ends, self.num_banks, self.groups, self.fixed_ridge, self.cache)

    def last(self):
        return MultiBankPrimalPrefix(self.writes, self.ends[-1:], self.num_banks, self.groups, self.fixed_ridge, self.cache)


@dataclass(frozen=True)
class MultiBankDualBoard:
    """Eval dual board over M content-routed banks with exact hit-weighted fusion."""

    features: torch.Tensor   # (N_boards, D_depths, W, 256)
    rows: torch.Tensor       # (N_total_prefixes,)
    coef: torch.Tensor       # (N_total_prefixes, D_depths, M, W, V)
    norm: torch.Tensor       # (N_total_prefixes, D_depths, M)
    v_rms: torch.Tensor      # (N_total_prefixes, D_depths, M)
    factors: torch.Tensor    # (N_total_prefixes, D_depths, M, W, W)
    roots: torch.Tensor      # (N_total_prefixes, D_depths, M, W)
    num_banks: int = 4
    groups: int = TAYLOR_GROUPS

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return MultiBankDualBoard(
            self.features, self.rows[index], self.coef[index], self.norm[index],
            self.v_rms[index], self.factors[index], self.roots[index],
            self.num_banks, self.groups,
        )

    @classmethod
    def join(cls, boards: list["MultiBankDualBoard"]) -> "MultiBankDualBoard":
        first = boards[0]
        width = max(b.coef.shape[-2] for b in boards)
        d_cnt, M, V = first.coef.shape[1], first.coef.shape[2], first.coef.shape[-1]
        dev = first.coef.device
        eye = torch.eye(width, dtype=first.factors.dtype, device=dev)
        feats = [first.features.new_zeros((1, d_cnt, width, KEYS))]
        rows = [first.rows.new_zeros((1,))]
        coefs = [first.coef.new_zeros((1, d_cnt, M, width, V))]
        norms = [first.norm.new_zeros((1, d_cnt, M))]
        vrmss = [first.v_rms.new_zeros((1, d_cnt, M))]
        facs = [eye.expand(1, d_cnt, M, width, width).clone()]
        rts = [first.roots.new_zeros((1, d_cnt, M, width))]
        board_offset = 1
        for b in boards:
            bw = b.coef.shape[-2]
            feats.append(F.pad(b.features, (0, 0, 0, width - b.features.shape[-2])))
            rows.append(b.rows + board_offset)
            board_offset += len(b.features)
            coefs.append(F.pad(b.coef, (0, 0, 0, width - bw)))
            norms.append(b.norm)
            vrmss.append(b.v_rms)
            if bw < width:
                pf = eye.expand(len(b), d_cnt, M, width, width).clone()
                pf[..., :bw, :bw] = b.factors
                facs.append(pf)
                rts.append(F.pad(b.roots, (0, width - bw)))
            else:
                facs.append(b.factors)
                rts.append(b.roots)
        return cls(
            torch.cat(feats), torch.cat(rows), torch.cat(coefs), torch.cat(norms),
            torch.cat(vrmss), torch.cat(facs), torch.cat(rts), first.num_banks, first.groups,
        )

    def read_full(self, depth: int, query_addr: torch.Tensor, indices: torch.Tensor):
        B, T, _ = query_addr.shape
        M = self.num_banks
        g_per_bank = self.groups // M
        addr_w = KEYS // M
        address = self.features[self.rows[indices[:, -1]], depth]  # (B, W, 256)
        W = address.shape[-2]
        if W == 0:
            z_v = query_addr.new_zeros((B, T, VALUE_WIDTH))
            z_1 = query_addr.new_zeros((B, T, 1))
            return z_v, z_1, z_1, z_1
        q_m = query_addr.double().reshape(B, T, M, addr_w).transpose(1, 2)  # (B, M, T, addr_w)
        k_m = address.double().reshape(B, W, M, addr_w).transpose(1, 2)     # (B, M, W, addr_w)
        kern = multipole_kernel(q_m, k_m, groups=g_per_bank)                # (B, M, T, W)
        # coef[indices, depth] -> (B, T, M, W, V) -> transpose to (B, M, T, W, V)
        c_sel = self.coef[indices, depth].transpose(1, 2)
        r_m = (kern[..., None, :] @ c_sel).squeeze(-2).transpose(1, 2)      # (B, T, M, V)
        norm_m = self.norm[indices, depth]                                  # (B, T, M)
        vrms_m = self.v_rms[indices, depth]                                 # (B, T, M)
        hit_m = kern.new_zeros((B, T, M))
        k_f = kern.to(self.factors.dtype)
        for b in range(B):
            idx_list = indices[b].tolist()
            t0 = 0
            while t0 < T:
                p_id = idx_list[t0]
                t1 = t0 + 1
                while t1 < T and idx_list[t1] == p_id:
                    t1 += 1
                L = self.factors[p_id, depth]  # (M, W, W)
                rt = self.roots[p_id, depth]   # (M, W)
                rhs = (k_f[b, :, t0:t1, :] * rt[:, None, :]).transpose(-2, -1)  # (M, W, span)
                z = torch.linalg.solve_triangular(L, rhs, upper=False)
                hit_m[b, t0:t1, :] = z.square().sum(dim=1).transpose(0, 1).to(hit_m.dtype)
                t0 = t1
        hit_m = hit_m.clamp(0.0, 1.0)
        w_m = hit_m / (hit_m.sum(dim=-1, keepdim=True) + 1e-6)
        r = (w_m[..., None] * r_m).sum(dim=-2)
        norm = (w_m * norm_m).sum(dim=-1, keepdim=True)
        vrms = (w_m * vrms_m).sum(dim=-1, keepdim=True)
        hit = hit_m.max(dim=-1, keepdim=True).values
        return r.to(query_addr.dtype), norm.to(query_addr.dtype), hit.to(query_addr.dtype), vrms.to(query_addr.dtype)


@dataclass(frozen=True)
class MultiBankSolvedBoard:
    """Fast batched dual training board over M independent content-routed banks."""

    writes: tuple
    chunks: tuple
    order: torch.Tensor
    retain_solves: bool
    num_banks: int = 4
    groups: int = TAYLOR_GROUPS
    fixed_ridge: float | None = 0.05
    final_tables: list = field(default_factory=list)
    keep_intermediates: bool = False

    def _chunk_read_full(self, chunk: ReadChunk, kernel: torch.Tensor, coef, norm, v_rms, factor, root):
        # kernel: (B*T, M, W); coef: (P, B, M, W, V); factor: (P, B, M, W, W); root: (P, B, M, W)
        M = self.num_banks
        B = coef.shape[1]
        block = max(1, SOLVE_BYTES * 4 // (8 * chunk.width * VALUE_WIDTH * M))
        vals, norms, hits, vrmss = [], [], [], []
        for tokens, rows, prefixes in zip(*(x.split(block) for x in (chunk.tokens, chunk.rows, chunk.prefixes)), strict=True):
            k_slice = kernel[tokens, :, :chunk.width]  # (N_tok, M, W)
            c_sel = coef[prefixes, rows]               # (N_tok, M, W, V)
            r_m = (k_slice.unsqueeze(-2) @ c_sel).squeeze(-2)  # (N_tok, M, V)
            norm_m = norm[prefixes, rows]              # (N_tok, M)
            vrms_m = v_rms[prefixes, rows]             # (N_tok, M)
            hit_m = _batched_dual_hit(k_slice, factor, root, prefixes, rows, B).clamp(0.0, 1.0)
            w_m = hit_m / (hit_m.sum(dim=-1, keepdim=True) + 1e-6)
            vals.append((w_m[..., None] * r_m).sum(dim=-2).float())
            norms.append((w_m * norm_m).sum(dim=-1, keepdim=True).float())
            hits.append(hit_m.max(dim=-1, keepdim=True).values.float())
            vrmss.append((w_m * vrms_m).sum(dim=-1, keepdim=True).float())
        return torch.cat(vals), torch.cat(norms), torch.cat(hits), torch.cat(vrmss)

    def read_rows(self, depth: int, hidden: torch.Tensor, query_address_fn):
        width = max(w.features.shape[-2] for w in self.writes)
        if not width:
            z_v = hidden.new_zeros((*hidden.shape[:-1], VALUE_WIDTH), dtype=torch.float32)
            z_1 = hidden.new_zeros((*hidden.shape[:-1], 1), dtype=torch.float32)
            return z_v, z_1, z_1, z_1
        M = self.num_banks
        g_per_bank = self.groups // M
        addr_w = KEYS // M
        addresses = torch.stack([
            F.pad(w.features[depth], (0, 0, 0, width - w.features.shape[-2])) for w in self.writes
        ])  # (B, W, 256)
        final = False
        reuse = False

        def products(source, hidden_in):
            q_addr = query_address_fn(hidden_in)  # (B, T, 256)
            B, T, _ = q_addr.shape
            q_m = q_addr.reshape(B, T, M, addr_w).transpose(1, 2)       # (B, M, T, addr_w)
            k_m = source.reshape(B, width, M, addr_w).transpose(1, 2)   # (B, M, W, addr_w)
            gram, kern = multipole_gram_and_kernel(q_m, k_m, groups=g_per_bank, need_gram=not reuse)
            # gram: (B, M, W, W), kern: (B, M, T, W) -> transpose kern to (B*T, M, W)
            return gram, kern.transpose(1, 2).flatten(0, 1)

        if self.keep_intermediates and torch.is_grad_enabled():
            gram, kernel = checkpoint(
                products, addresses, hidden,
                use_reentrant=False, preserve_rng_state=False, context_fn=projection_contexts,
            )
        else:
            gram, kernel = recompute(products, addresses, hidden)

        if not reuse:
            gates = torch.stack([
                F.pad(w.gates[depth], (0, width - w.gates.shape[-1])) for w in self.writes
            ]).double()  # (B, M, W)
            values = torch.stack([
                F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2])) for w in self.writes
            ]).double()[:, None, :, :].expand(-1, M, -1, -1)  # (B, M, W, V)

        reads = []
        for i, chunk in enumerate(self.chunks):
            if reuse:
                reads.append(recompute(self._chunk_read_full, chunk, kernel, *self.final_tables[i]))
                continue

            def run_solve(g_mat, gt, val, ends=chunk.ends, count=chunk.width):
                ends_m = ends[..., None].expand(*ends.shape, M)
                return variant_dual_solve_chunk(
                    g_mat, gt, val, ends_m, count,
                    fixed_ridge=self.fixed_ridge, ridge_width=KEYS // M, need_factor=True,
                )

            if final or self.retain_solves:
                tables = run_solve(gram, gates, values) if self.retain_solves else recompute(run_solve, gram, gates, values)
                if final:
                    self.final_tables.append(tables)
                reads.append(recompute(self._chunk_read_full, chunk, kernel, *tables))
            else:
                def solve_read(kern, g_mat, gt, val, ch=chunk, rs=run_solve):
                    return self._chunk_read_full(ch, kern, *rs(g_mat, gt, val))
                reads.append(recompute(solve_read, kernel, gram, gates, values))

        return tuple(
            torch.cat(parts)[self.order].reshape(*hidden.shape[:-1], -1)
            for parts in zip(*reads, strict=True)
        )


def multibank_prefix_tables(writes, ticks, *, num_banks=4, groups=TAYLOR_GROUPS, fixed_ridge=0.05, spd=True, pinned=False):
    stops, indices = prefix_ends(writes, ticks)
    ends = (
        host_tensor(stops, writes.features.device)
        if spd or pinned
        else writes.features.new_tensor(stops, dtype=torch.long)
    )
    count = writes.features.shape[-2]
    M = num_banks
    g_per_bank = groups // M
    addr_w = KEYS // M
    if not count:
        shape = (len(ends), len(DEPTHS), M)
        board = MultiBankDualBoard(
            writes.features[None], ends.new_zeros(len(ends)),
            writes.values.new_zeros((*shape, 0, VALUE_WIDTH), dtype=torch.float64),
            writes.values.new_zeros(shape, dtype=torch.float64),
            writes.values.new_zeros(shape, dtype=torch.float64),
            writes.values.new_zeros((*shape, 0, 0), dtype=torch.float64),
            writes.values.new_zeros((*shape, 0), dtype=torch.float64),
            M, groups,
        )
        return board, indices

    gates = writes.gates.double()  # (D, M, W)
    values = writes.values.double()[:, None, :, :].expand(-1, M, -1, -1)  # (D, M, W, V)
    k_m = writes.features.double().reshape(len(DEPTHS), count, M, addr_w).transpose(1, 2)  # (D, M, W, addr_w)
    kernel = multipole_kernel(k_m, k_m, groups=g_per_bank)  # (D, M, W, W)
    f_dtype = torch.float64 if torch.is_grad_enabled() else torch.float32
    eye_full = torch.eye(count, dtype=f_dtype, device=kernel.device)
    coefs, norms, vrmss, facs, rts = [], [], [], [], []
    for start, stop, width in solve_chunks(stops, len(DEPTHS) * M):
        ends_m = ends[start:stop, None, None].expand(-1, len(DEPTHS), M)
        coef, norm, v_rms, fac, rt = variant_dual_solve_chunk(
            kernel, gates, values, ends_m, width,
            fixed_ridge=fixed_ridge, ridge_width=KEYS // M, need_factor=True,
        )
        coefs.append(F.pad(coef, (0, 0, 0, count - width)))
        norms.append(norm)
        vrmss.append(v_rms)
        fac_c, rt_c = fac.to(f_dtype), rt.to(f_dtype)
        if width < count:
            pf = eye_full.expand(stop - start, len(DEPTHS), M, count, count).clone()
            pf[..., :width, :width] = fac_c
            facs.append(pf)
            rts.append(F.pad(rt_c, (0, count - width)))
        else:
            facs.append(fac_c)
            rts.append(rt_c)
    board = MultiBankDualBoard(
        writes.features[None], ends.new_zeros(len(ends)),
        torch.cat(coefs), torch.cat(norms), torch.cat(vrmss),
        torch.cat(facs), torch.cat(rts), M, groups,
    )
    return board, indices


def multibank_merge_writes(streams, blocks, *, spd=False):
    """Merge per-stream (key (D,W,256), gate (D,M,W), value (D,W,V)) chronologically."""
    ticks = [tick for stream in streams for tick in stream.ticks[1:]]
    order = sorted(range(len(ticks)), key=ticks.__getitem__)
    key = torch.cat([b[0] for b in blocks], dim=1)
    gate = torch.cat([b[1] for b in blocks], dim=2)
    value = torch.cat([b[2] for b in blocks], dim=1)
    idx = host_tensor(order, key.device) if spd else key.new_tensor(order, dtype=torch.long)
    return CausalWrites(tuple(ticks[i] for i in order), key[:, idx], value[:, idx], gate[:, :, idx])


class MultiBankTaylorP4Runner(VariantTaylorP4Runner):
    """Wilder Bet 1: M independent content-routed primal boards with hit-weighted fusion."""

    def __init__(
        self,
        host,
        tokenizer,
        *,
        num_banks: int = 4,
        router_temp: float = 1.0,
        router_noise: float = 0.15,
        read_floor: float = 0.10,
        write_gate_start: float = 0.10,
        fixed_ridge: float | None = 0.05,
        squelch_mode: str = "hit_vrms",
        null_anchor_gate: bool = False,
        **kwargs,
    ):
        if TAYLOR_GROUPS % num_banks != 0:
            raise ValueError(f"num_banks={num_banks} must divide TAYLOR_GROUPS={TAYLOR_GROUPS}")
        self.num_banks = int(num_banks)
        self.router_temp = float(router_temp)
        self.router_noise = float(router_noise)
        self.last_bank_entropy: float | None = None
        super().__init__(
            host,
            tokenizer,
            read_floor=read_floor,
            write_gate_start=write_gate_start,
            kernel_mode="multipole",
            fixed_ridge=fixed_ridge,
            squelch_mode=squelch_mode,
            null_anchor_gate=null_anchor_gate,
            **kwargs,
        )
        width = host.config.hidden_size
        # Replace write_gates (width->1) with routed bank gates (width->M+1)
        self.write_gates = nn.ModuleList(Projection(width, num_banks + 1) for _ in DEPTHS)
        init_logit = math.log(write_gate_start / (1.0 - write_gate_start))
        for gate_mod in self.write_gates:
            with torch.no_grad():
                gate_mod.base.weight[0].zero_()
                gate_mod.base.bias[0].fill_(init_logit)
                gate_mod.base.weight[1:].mul_(0.1)  # tiny symmetry-breaking init for bank routers
                gate_mod.base.bias[1:].zero_()

    @property
    def bank_feature_width(self) -> int:
        g_per_bank = self.taylor_groups // self.num_banks
        head_dim = KEYS // self.taylor_groups
        return g_per_bank * (head_dim + head_dim * (head_dim + 1) // 2)

    def _use_primal(self, state) -> bool:
        return self.force_primal or len(state.ticks) >= self.bank_feature_width

    def geometry(self):
        base = super().geometry()
        if not hasattr(self, "num_banks"):
            return base
        dm = self.bank_feature_width
        base.update(
            num_banks=self.num_banks,
            bank_feature_width=dm,
            primal_state_bytes_per_depth_fp64=self.num_banks * dm * (dm + VALUE_WIDTH) * 8,
            router_temp=self.router_temp,
        )
        return base

    def _route_gates(self, raw_logits: torch.Tensor) -> torch.Tensor:
        """Map (..., M+1) logits -> (..., M) per-bank gates g * softmax(r/T)."""
        g_tot = raw_logits[..., :1].sigmoid()
        r_log = raw_logits[..., 1:] / self.router_temp
        if self.training and self.router_noise > 0.0:
            r_log = r_log + self.router_noise * torch.randn_like(r_log)
        probs = F.softmax(r_log, dim=-1)
        with torch.no_grad():
            ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1).mean()
            self.last_bank_entropy = float(ent.item())
        return g_tot * probs

    def writer_values(self, tokens):
        ids = self.omega.new_tensor(tokens, dtype=torch.long)
        with torch.no_grad():
            self.capture = {}
            try:
                final = self.host.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, 1:]
                hidden = [self.capture[i][0, :-1] for i in range(len(DEPTHS))]
            finally:
                self.capture = None
            frozen = self.host.get_input_embeddings()(ids[1:])[..., :VALUE_WIDTH].float()
        final = F.rms_norm(final.float(), final.shape[-1:], eps=1e-6)
        cue = self.lexical_cue(ids[:-1])
        keys = torch.stack([self.features(h, i, self.write_keys[i], cue) for i, h in enumerate(hidden)])
        # gates: (D, M, W)
        gates = torch.stack([self._route_gates(g(final)).transpose(0, 1) for g in self.write_gates])
        if self.value_gates is not None:
            values = torch.stack([
                (frozen + m(final)) * c(final).sigmoid()
                for m, c in zip(self.residuals, self.value_gates, strict=True)
            ])
        else:
            values = torch.stack([frozen + m(final) for m in self.residuals])
        return keys, gates, values

    def batch_writer_values(self, streams):
        device = self.omega.device
        inputs = [torch.tensor(stream.ids) for stream in streams]
        lengths = self.to_device(torch.tensor([len(ids) for ids in inputs]))
        ids = self.to_device(nn.utils.rnn.pad_sequence(inputs, batch_first=True))
        positions = torch.arange(ids.shape[1], device=device)
        self.capture = {}
        try:
            with torch.no_grad():
                last = self.host.model(
                    input_ids=ids, attention_mask=positions < lengths[:, None], use_cache=False
                ).last_hidden_state[:, 1:]
                hidden = [self.capture[i][:, :-1] for i in range(len(DEPTHS))]
                frozen = self.host.get_input_embeddings()(ids[:, 1:])[..., :VALUE_WIDTH].float()
        finally:
            self.capture = None
        last = F.rms_norm(last.float(), (last.shape[-1],), eps=1e-6)
        cue = self.lexical_cue(ids[:, :-1], positions[1:] < lengths[:, None])
        key = torch.stack([self.features(h, i, self.write_keys[i], cue) for i, h in enumerate(hidden)], dim=2)
        # gate: (B, T, D, M)
        gate = torch.stack([self._route_gates(p(last)) for p in self.write_gates], dim=2)
        if self.value_gates is not None:
            value = torch.stack([
                (frozen + p(last)) * c(last).sigmoid()
                for p, c in zip(self.residuals, self.value_gates, strict=True)
            ], dim=2)
        else:
            value = torch.stack([frozen + p(last) for p in self.residuals], dim=2)
        return key, gate, value

    def state(self, streams, *, finish, writer_cache=None):
        blocks = []
        self.write_addresses = True
        try:
            for stream in streams:
                if writer_cache is None:
                    blocks.append(self.writer_values(stream.ids))
                else:
                    blocks.append(self.cached_writes(stream.ids, writer_cache))
        finally:
            self.write_addresses = False
        return multibank_merge_writes(streams, blocks, spd=self.spd_solve)

    def _primal_prefix(self, state, ticks):
        ends, rows = prefix_ends(state, ticks)
        return MultiBankPrimalPrefix(
            state, tuple(ends[i] for i in rows),
            num_banks=self.num_banks, groups=self.taylor_groups, fixed_ridge=self.fixed_ridge,
        )

    def read(self, hidden, name, depth):
        project = self.write_keys[0] if name == "0" else self.read_keys[name]
        delivery, cue = self.delivery, self.query_cue
        if isinstance(delivery, VariantPrimalDelivery):
            value, bound, hit, v_rms = delivery.read_full(depth, self.address(hidden, project, cue))
        elif isinstance(delivery.board, MultiBankSolvedBoard):
            value, bound, hit, v_rms = delivery.board.read_rows(depth, hidden, lambda h: self.address(h, project, cue))
        elif isinstance(delivery.board, MultiBankDualBoard):
            value, bound, hit, v_rms = delivery.board.read_full(depth, self.address(hidden, project, cue), delivery.indices)
        else:
            return super().read(hidden, name, depth)
        return self.inject_variant(hidden, name, value, bound, hit, v_rms)

    def _taylor_loss_from_writes(self, examples, streams, key, gate, value, *, output_limit):
        blocks = {
            id(stream): (
                key[i, :stream.write_count].transpose(0, 1),          # (D, W, 256)
                gate[i, :stream.write_count].permute(1, 2, 0),        # (D, M, W)
                value[i, :stream.write_count].transpose(0, 1),        # (D, W, V)
            )
            for i, stream in enumerate(streams)
        }
        requests, targets, positions, states, clocks = [], [], [], [], []
        for group, jobs in examples:
            finish = self.finish(group)
            for job in jobs:
                stream = group[job.requester]
                target = (*self.tokenizer.encode(job.answer, add_special_tokens=False), self.tokenizer.eos_token_id)
                peers = tuple(peer for i, peer in enumerate(group) if i != job.requester)
                state = multibank_merge_writes(peers, [blocks[id(peer)] for peer in peers], spd=self.spd_solve)
                ticks = (*stream.ticks[:-1], *((finish,) * len(target)))
                states.append(state)
                clocks.append(ticks)
                requests.append(torch.tensor((*stream.ids, *target[:-1])))
                targets.append(torch.tensor(target))
                positions.append(torch.arange(len(stream.ids) - 1, len(stream.ids) - 1 + len(target)))
        width = max(map(len, requests))
        if self.solve_on_read and not any(self._use_primal(s) for s in states):
            jobs_list = [(s, *prefix_ends(s, t)) for s, t in zip(states, clocks, strict=True)]
            writes_t, ends_t, indices_t = zip(*jobs_list, strict=True)
            prefix_count = max(map(len, ends_t))
            schedule = tuple(zip(*(e + [e[-1]] * (prefix_count - len(e)) for e in ends_t), strict=True))
            stops = [max(e) for e in schedule]
            order = [0] * (len(writes_t) * width)
            chunks, placed, matrix, rhs = [], 0, 0, 0
            dev = self.omega.device
            for start, stop, count in solve_chunks(stops, len(writes_t) * self.num_banks):
                matrix += (stop - start) * len(writes_t) * self.num_banks * count**2 * 8
                rhs += (stop - start) * len(writes_t) * self.num_banks * count * VALUE_WIDTH * 8
                tokens, rows, local = [], [], []
                for row, prefixes in enumerate(indices_t):
                    if prefixes[-1] < start:
                        continue
                    left = bisect_left(prefixes, start)
                    right = width if prefixes[-1] < stop else bisect_left(prefixes, stop)
                    for token in range(left, right):
                        tokens.append(row * width + token)
                        rows.append(row)
                        local.append(prefixes[min(token, len(prefixes) - 1)] - start)
                        order[tokens[-1]] = placed
                        placed += 1
                chunks.append(
                    ReadChunk(
                        count,
                        host_tensor(schedule[start:stop], dev),
                        host_tensor(tokens, dev),
                        host_tensor(rows, dev),
                        host_tensor(local, dev),
                        True,
                    )
                )
            retain = False
            delivery = Delivery(
                MultiBankSolvedBoard(
                    writes_t, tuple(chunks), host_tensor(order, dev), retain,
                    num_banks=self.num_banks, groups=self.taylor_groups, fixed_ridge=self.fixed_ridge,
                    keep_intermediates=self.keep_intermediates,
                ),
                None,
            )
        else:
            delivery = VariantPrimalDelivery(tuple(
                self._primal_prefix(state, ticks).sized(width)
                for state, ticks in zip(states, clocks, strict=True)
            ))
        return self.batch_answer_loss(requests, targets, positions, delivery)

    def decode_tables(self, requests):
        active = [(stream, finish, state) for stream, finish, state in requests if state is not None]
        if any(self._use_primal(state) for _, _, state in active):
            return [self._primal_prefix(state, (*stream.ticks[:-1], finish)) for stream, finish, state in active]
        return [
            multibank_prefix_tables(
                state, (*stream.ticks[:-1], finish),
                num_banks=self.num_banks, groups=self.taylor_groups,
                fixed_ridge=self.fixed_ridge, spd=self.spd_solve,
            )
            for stream, finish, state in active
        ]

    def cached_deliveries(self, tables, width):
        if isinstance(tables[0], MultiBankPrimalPrefix):
            return (
                VariantPrimalDelivery(tuple(row.sized(width, left=True) for row in tables)),
                VariantPrimalDelivery(tuple(row.last() for row in tables)),
            )
        boards, rows, offset = [], [], 1
        for board, indices in tables:
            boards.append(board)
            row = [i + offset for i in indices]
            rows.append([0] * (width - len(row)) + row)
            offset += len(board)
        joined_b = MultiBankDualBoard.join(boards)
        dev = joined_b.rows.device
        full = Delivery(joined_b, host_tensor(rows, dev))
        last = full.indices[:, -1]
        return full, Delivery(joined_b[last], torch.arange(len(last), device=dev)[:, None])

    def merge_deliveries(self, deliveries):
        if len(deliveries) == 1:
            return deliveries[0]
        if isinstance(deliveries[0], VariantPrimalDelivery):
            return VariantPrimalDelivery(tuple(row for d in deliveries for row in d.rows))
        joined_b = MultiBankDualBoard.join([d.board for d in deliveries])
        return Delivery(joined_b, torch.arange(1, len(joined_b), device=joined_b.rows.device)[:, None])

    def zero(self, real, finish):
        if isinstance(real, CausalWrites):
            return CausalWrites((), real.features[:, :0], real.values[:, :0], real.gates[:, :, :0])
        return super().zero(real, finish)


# ---------------------------------------------------------------------------
# Wilder Bet 2: Two-Round Synchronous Reflexive Broadcast
# ---------------------------------------------------------------------------


class TwoRoundBroadcastTaylorP4Runner(VariantTaylorP4Runner):
    """Wilder Bet 2: Two synchronous parallel broadcast rounds over O(1) boards B^(1) -> B^(2).

    Round 1: all N agents write blindly in parallel into B^(1) (requesters broadcast active queries).
    Round 2: all N agents read B^(1) (excluding self) in parallel and write into B^(2) using shared
             interface weights; requesters answer from B^(2). Order-free, constant-round, O(1) state.
    """

    def __init__(
        self,
        host,
        tokenizer,
        *,
        detach_round1: bool = True,
        **kwargs,
    ):
        self.detach_round1 = bool(detach_round1)
        super().__init__(host, tokenizer, **kwargs)

    def geometry(self):
        base = super().geometry()
        if hasattr(self, "detach_round1"):
            base.update(broadcast_rounds=2, detach_round1=self.detach_round1)
        return base

    def _batch_writer_values_with_delivery(self, streams, delivery):
        """Run writer pass while each stream reads its Round-1 peer board delivery."""
        device = self.omega.device
        inputs = [torch.tensor(stream.ids) for stream in streams]
        lengths = self.to_device(torch.tensor([len(ids) for ids in inputs]))
        ids = self.to_device(nn.utils.rnn.pad_sequence(inputs, batch_first=True))
        positions = torch.arange(ids.shape[1], device=device)
        mask = positions < lengths[:, None]
        self.capture = {}
        self.delivery = delivery
        try:
            ctx = torch.no_grad() if self.detach_round1 else torch.enable_grad()
            with ctx:
                last = self.query_forward(
                    self.host.model, ids, mask, attention_mask=mask, use_cache=False
                ).last_hidden_state[:, 1:]
                hidden = [self.capture[i][:, :-1] for i in range(len(DEPTHS))]
                frozen = self.host.get_input_embeddings()(ids[:, 1:])[..., :VALUE_WIDTH].float()
        finally:
            self.capture = None
            self.delivery = None
        last = F.rms_norm(last.float(), (last.shape[-1],), eps=1e-6)
        cue = self.lexical_cue(ids[:, :-1], positions[1:] < lengths[:, None])
        key = torch.stack([self.features(h, i, self.write_keys[i], cue) for i, h in enumerate(hidden)], dim=2)
        gate = torch.stack([p(last).sigmoid() for p in self.write_gates], dim=2)
        if self.value_gates is not None:
            value = torch.stack([
                (frozen + p(last)) * c(last).sigmoid()
                for p, c in zip(self.residuals, self.value_gates, strict=True)
            ], dim=2)
        else:
            value = torch.stack([frozen + p(last) for p in self.residuals], dim=2)
        return key, gate, value

    def _round1_delivery_for_groups(self, groups, r1_blocks, max_width: int):
        """Build Round-1 peer delivery (each agent reads all other agents in its group up to its own ticks)."""
        states, clocks = [], []
        for group in groups:
            finish = self.finish(group)
            for idx, stream in enumerate(group):
                peers = tuple(p for j, p in enumerate(group) if j != idx)
                if peers:
                    b_list = [r1_blocks[id(p)] for p in peers]
                    if self.detach_round1:
                        b_list = [(k.detach(), g.detach(), v.detach()) for k, g, v in b_list]
                    st = merge_writes(peers, b_list, spd=self.spd_solve)
                else:
                    k0, g0, v0 = r1_blocks[id(stream)]
                    st = CausalWrites((), k0[:, :0].detach(), v0[:, :0].detach(), g0[:, :0].detach())
                states.append(st)
                # Causal Round-1 read: each token reads peer Round-1 writes strictly before finish (or its tick)
                # Note: Round 2 starts synchronously after Round 1 finishes, so every agent sees complete Round-1 peer writes!
                clocks.append((finish,) * len(stream.ids))
        if self.solve_on_read and not any(self._use_primal(s) for s in states):
            jobs = [(s, *prefix_ends(s, t)) for s, t in zip(states, clocks, strict=True)]
            return variant_solved_delivery(
                jobs, max_width, self.omega.device,
                kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge, need_hit=self._need_hit, need_vrms=self._need_vrms,
                keep_intermediates=self.keep_intermediates,
            )
        return VariantPrimalDelivery(tuple(
            self._primal_prefix(s, t).sized(max_width) for s, t in zip(states, clocks, strict=True)
        ))

    def batch_loss(self, examples, *, output_limit):
        groups = [group for group, _ in examples]
        streams = [stream for group in groups for stream in group]
        max_width = max(len(s.ids) for s in streams)
        self.write_addresses = True
        try:
            # Round 1: blind parallel writes
            if self.detach_round1:
                with torch.no_grad():
                    k1, g1, v1 = self.batch_writer_values(streams)
            else:
                k1, g1, v1 = self.batch_writer_values(streams)
            r1_blocks = {
                id(s): (
                    k1[i, :s.write_count].transpose(0, 1),
                    g1[i, :s.write_count].squeeze(-1).transpose(0, 1),
                    v1[i, :s.write_count].transpose(0, 1),
                )
                for i, s in enumerate(streams)
            }
            delivery_r1 = self._round1_delivery_for_groups(groups, r1_blocks, max_width)
            # Round 2: reflexive parallel writes after reading Round-1 peer board
            k2, g2, v2 = self._batch_writer_values_with_delivery(streams, delivery_r1)
        finally:
            self.write_addresses = False
        return self._taylor_loss_from_writes(examples, streams, k2, g2, v2, output_limit=output_limit)

    def state_two_round(self, peers, *, round1_group, finish):
        """Eval helper: Round 1 runs over `round1_group`, Round 2 writes come strictly from `peers`."""
        all_streams = list(dict.fromkeys((*round1_group, *peers)))
        self.write_addresses = True
        try:
            with torch.no_grad():
                k1, g1, v1 = self.batch_writer_values(all_streams)
                r1_blocks = {
                    id(s): (
                        k1[i, :s.write_count].transpose(0, 1),
                        g1[i, :s.write_count].squeeze(-1).transpose(0, 1),
                        v1[i, :s.write_count].transpose(0, 1),
                    )
                    for i, s in enumerate(all_streams)
                }
                # Build Round-1 peer delivery for each peer in `peers` (each sees round1_group \ {self})
                peer_list = list(peers)
                if not peer_list:
                    k0, g0, v0 = next(iter(r1_blocks.values()))
                    return CausalWrites((), k0[:, :0], v0[:, :0], g0[:, :0])
                max_w = max(len(s.ids) for s in peer_list)
                states, clocks = [], []
                for p in peer_list:
                    others = [s for s in round1_group if s is not p]
                    if others:
                        st = merge_writes(others, [r1_blocks[id(s)] for s in others], spd=self.spd_solve)
                    else:
                        k0, g0, v0 = r1_blocks[id(p)]
                        st = CausalWrites((), k0[:, :0], v0[:, :0], g0[:, :0])
                    states.append(st)
                    clocks.append((finish,) * len(p.ids))
                if any(self._use_primal(s) for s in states):
                    deliv = VariantPrimalDelivery(tuple(
                        self._primal_prefix(s, t).sized(max_w) for s, t in zip(states, clocks, strict=True)
                    ))
                else:
                    deliv = variant_joined(
                        [
                            variant_prefix_tables(
                                s, t, kernel_mode=self.kernel_mode, groups=self.taylor_groups,
                                tau=self.taylor_tau, fixed_ridge=self.fixed_ridge,
                                need_hit=self._need_hit, need_vrms=self._need_vrms, spd=self.spd_solve,
                            )
                            for s, t in zip(states, clocks, strict=True)
                        ],
                        max_w, spd=self.spd_solve,
                    )
                k2, g2, v2 = self._batch_writer_values_with_delivery(peer_list, deliv)
        finally:
            self.write_addresses = False
        r2_blocks = [
            (
                k2[i, :s.write_count].transpose(0, 1),
                g2[i, :s.write_count].squeeze(-1).transpose(0, 1),
                v2[i, :s.write_count].transpose(0, 1),
            )
            for i, s in enumerate(peer_list)
        ]
        return merge_writes(peer_list, r2_blocks, spd=self.spd_solve)
