"""Unpinned FP32 Cholesky+IR subclass of VariantTaylorP4Runner for Cognition T4 training.

Keeps sealed `p4_taylor_variants.py` and `p4_fp32_solver_bench.py` byte-for-byte untouched
while adding composable FP32 Cholesky + 1 iterative refinement step (dual + O(1) primal,
with automatic FP64 fallback) that supports `screen3_multitoken=True`, `p3_qo_multibeam=True`,
and wide `value_width` (256 / 640).
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import groupby

import torch
import torch.nn.functional as F
from shared_board.keep_intermediates import projection_contexts
from shared_board.p4_realistic_capacity import (
    Delivery,
    ReadChunk,
    host_tensor,
    merge_writes,
    prefix_ends,
    recompute,
    reduce_to,
    solve_chunks,
)
from shared_board.p4_realistic_runner import DEPTHS, VALUE_WIDTH
from shared_board.p4_taylor_primal import TAYLOR_GROUPS, TAYLOR_TAU
from shared_board.p4_taylor_variants import (
    VariantDualBoard,
    VariantPrimalDelivery,
    VariantPrimalPrefix,
    VariantSolvedBoard,
    VariantTaylorP4Runner,
    _unit_heads,
    dispatch_features,
    dispatch_gram_and_kernel,
    dispatch_kernel,
    f64_device,
    variant_dual_solve_chunk,
    variant_feature_width,
    variant_primal_solve,
    variant_prefix_tables,
)
from shared_board.ridge_primitives import KEYS, RIDGE, SOLVE_BYTES, DualBoard, safe_sqrt
from torch.utils.checkpoint import checkpoint

FP32_IR_FALLBACKS = {"dual": 0, "primal": 0}


def multipole_kernel_dtype(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    work_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    uq, rq = _unit_heads(query_addr.to(work_dtype), groups=groups)
    uk, rk = _unit_heads(key_addr.to(work_dtype), groups=groups)
    head_dim = uq.shape[-1]
    uq = uq.transpose(-3, -2)
    uk = uk.transpose(-3, -2)
    rq = rq.transpose(-3, -2)
    rk = rk.transpose(-3, -2)
    c = uq @ uk.mT
    poly = (head_dim * (c.square() + c) - rq @ rk.mT) / float(2 * head_dim - 1)
    return poly.mean(dim=-3)


def multipole_gram_and_kernel_dtype(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    need_gram: bool = True,
    work_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    uq, rq = _unit_heads(query_addr.to(work_dtype), groups=groups)
    uk, rk = _unit_heads(key_addr.to(work_dtype), groups=groups)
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


def _dispatch_kernel_dtype(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    kernel_mode: str,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    work_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if kernel_mode in ("multipole", "multipole_q15"):
        return multipole_kernel_dtype(query_addr, key_addr, groups=groups, work_dtype=work_dtype)
    return dispatch_kernel(query_addr, key_addr, kernel_mode=kernel_mode, groups=groups, tau=tau).to(work_dtype)


def _dispatch_gram_and_kernel_dtype(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    kernel_mode: str,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    need_gram: bool = True,
    work_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    if kernel_mode in ("multipole", "multipole_q15"):
        return multipole_gram_and_kernel_dtype(
            query_addr, key_addr, groups=groups, need_gram=need_gram, work_dtype=work_dtype
        )
    g, k = dispatch_gram_and_kernel(
        query_addr, key_addr, kernel_mode=kernel_mode, groups=groups, tau=tau, need_gram=need_gram
    )
    return (None if g is None else g.to(work_dtype)), k.to(work_dtype)


def _fp32_dual_setup(kernel, gates, values, ends, count, ridge_width, ridge_floor, fixed_ridge, work_dtype):
    k = kernel[..., :count, :count].to(work_dtype)
    g_in = gates[..., :count].to(work_dtype)
    v_in = values[..., :count, :].to(work_dtype)
    squares = k.diagonal(dim1=-2, dim2=-1)
    ends_2d = ends[:, None] if ends.ndim == 1 else ends
    seen = (torch.arange(count, device=k.device) < ends_2d[..., None]).to(work_dtype)
    gate = g_in * seen
    root = g_in.clamp_min(0.0).sqrt() * seen
    pre = (gate * squares).sum(-1) / ridge_width
    if fixed_ridge is not None:
        ridge = k.new_full(gate.shape[:-1], float(fixed_ridge))
    else:
        ridge = RIDGE * pre.clamp_min(ridge_floor)
    mask = seen[..., :, None] * seen[..., None, :]
    visible = k * mask
    rhs = v_in * seen[..., None]
    return k, squares, seen, gate, root, pre, ridge, mask, visible, rhs


def _factor_inverse(factor: torch.Tensor) -> torch.Tensor | None:
    """L^-1 on the Apple GPU, whose batched triangular solve is ~10x slower than the CPU's; None elsewhere."""
    return torch.linalg.inv(factor) if factor.device.type == "mps" else None


def _factor_solve(factor: torch.Tensor, rhs: torch.Tensor, inverse: torch.Tensor | None) -> torch.Tensor:
    """(L L^T)^-1 rhs: two triangular solves, or two batched matmuls with L^-1 when `inverse` is given."""
    if inverse is not None:
        return inverse.mT @ (inverse @ rhs)
    half = torch.linalg.solve_triangular(factor, rhs, upper=False)
    return torch.linalg.solve_triangular(factor.mT, half, upper=True)


def _wide_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b for the FP64 residual; on a Mac's CPU through numpy (Accelerate), ~11% faster than torch's on the M4 Max.
    Elsewhere (the CUDA hosts' CPU callers included) torch's matmul, so their results keep their exact bits."""
    if a.device.type == "cpu" and torch.backends.mps.is_available():
        return torch.from_numpy(a.numpy() @ b.numpy())
    return a @ b


class FP32CholeskyIRDual(torch.autograd.Function):
    """Batched FP32 Cholesky + mixed-precision iterative refinement dual solver with automatic FP64 fallback."""

    @staticmethod
    def forward(
        ctx,
        kernel,
        gates,
        values,
        ends,
        count,
        ridge_width=KEYS,
        ridge_floor=1e-12,
        fixed_ridge=None,
        ir_steps=1,
        residual_fp64=False,
        fp64_fallback=True,
    ):
        shapes = kernel.shape, gates.shape, values.shape
        k_dtype, g_dtype, v_dtype = kernel.dtype, gates.dtype, values.dtype
        k, squares, seen, gate, root, pre, ridge, mask, visible, rhs = _fp32_dual_setup(
            kernel, gates, values, ends, count, ridge_width, ridge_floor, fixed_ridge, torch.float32
        )
        eye = torch.eye(count, dtype=torch.float32, device=k.device)
        spd_sys = root[..., :, None] * visible * root[..., None, :] + ridge[..., None, None] * eye
        spd_sys = 0.5 * (spd_sys + spd_sys.mT)
        factor, info = torch.linalg.cholesky_ex(spd_sys, check_errors=False)
        used_fp64 = False
        if fp64_fallback and bool((info != 0).any().item()):
            FP32_IR_FALLBACKS["dual"] += 1
            used_fp64 = True
            wide = f64_device(kernel.device)  # on MPS the whole fallback solve runs on the CPU
            k, squares, seen, gate, root, pre, ridge, mask, visible, rhs = _fp32_dual_setup(
                kernel.to(wide), gates.to(wide), values.to(wide), ends.to(wide), count,
                ridge_width, ridge_floor, fixed_ridge, torch.float64,
            )
            eye64 = torch.eye(count, dtype=torch.float64, device=k.device)
            spd_sys = root[..., :, None] * visible * root[..., None, :] + ridge[..., None, None] * eye64
            spd_sys = 0.5 * (spd_sys + spd_sys.mT)
            factor, _ = torch.linalg.cholesky_ex(spd_sys, check_errors=False)

        inverse = _factor_inverse(factor)
        rhs_s = root[..., None] * rhs
        w = _factor_solve(factor, rhs_s, inverse)
        ctx.sys64 = None
        if not used_fp64 and ir_steps > 0:
            if residual_fp64:
                wide = f64_device(k.device)
                sys64 = spd_sys.to(wide).double()
                if wide != k.device:  # kept for the backward on MPS: saves a device copy and widening per call
                    ctx.sys64 = sys64
                rhs64 = rhs_s.to(wide).double()
                w64 = w.to(wide).double()
                for _ in range(ir_steps):
                    res = (rhs64 - _wide_matmul(sys64, w64)).float().to(k.device)
                    dw = _factor_solve(factor, res, inverse)
                    if ir_steps == 1:  # FP64 has >= 2*24+2 bits, so rounding w + dw to FP64 then FP32 equals the FP32 add
                        w = w + dw
                    else:
                        w64 = w64 + dw.to(wide).double()
                if ir_steps > 1:
                    w = w64.float().to(k.device)
            else:
                for _ in range(ir_steps):
                    res = rhs_s - spd_sys @ w
                    dw = _factor_solve(factor, res, inverse)
                    w = w + dw

        coef = root[..., None] * w
        product = visible @ coef
        square = (coef * product).sum((-2, -1))
        solved = (rhs - product) / ridge[..., None, None]
        ctx.save_for_backward(squares, seen, gate, root, pre, mask, visible, spd_sys, factor, inverse, solved, coef, product, square)
        ctx.shapes = shapes
        ctx.dtypes = (k_dtype, g_dtype, v_dtype)
        ctx.count = count
        ctx.ridge_width = ridge_width
        ctx.ridge_floor = ridge_floor
        ctx.fixed_ridge = fixed_ridge
        ctx.ir_steps = ir_steps
        ctx.residual_fp64 = residual_fp64
        ctx.used_fp64 = used_fp64
        ctx.device = kernel.device
        return coef.to(kernel.device, k_dtype), safe_sqrt(square).to(kernel.device, k_dtype)

    @staticmethod
    def backward(ctx, grad_coef, grad_norm):
        squares, seen, gate, root, pre, mask, visible, spd_sys, factor, inverse, solved, coef, product, square = ctx.saved_tensors
        kernel_shape, gates_shape, values_shape = ctx.shapes
        k_dtype, g_dtype, v_dtype = ctx.dtypes
        work_dtype = factor.dtype
        with torch.enable_grad():
            leaf = square.detach().requires_grad_()
            # two steps: torch 2.14's MPS tensor .to("cpu", float64) in one call returns garbage
            grad_square, = torch.autograd.grad(safe_sqrt(leaf), leaf, grad_norm.to(square.device).to(square.dtype))
        grad_square = grad_square.to(work_dtype)[..., None, None]
        direction = grad_coef.to(factor.device).to(work_dtype) + (2.0 * grad_square) * product
        rhs_b = root[..., None] * direction
        u = _factor_solve(factor, rhs_b, inverse)
        if not ctx.used_fp64 and ctx.ir_steps > 0:
            if ctx.residual_fp64:
                wide = f64_device(factor.device)
                sys64 = ctx.sys64 if ctx.sys64 is not None else spd_sys.to(wide).double()
                rhs64 = rhs_b.to(wide).double()
                u64 = u.to(wide).double()
                for _ in range(ctx.ir_steps):
                    res = (rhs64 - _wide_matmul(sys64, u64)).float().to(factor.device)
                    du = _factor_solve(factor, res, inverse)
                    if ctx.ir_steps == 1:  # as in the forward: the FP32 add rounds the exact FP64 sum identically
                        u = u + du
                    else:
                        u64 = u64 + du.to(wide).double()
                if ctx.ir_steps > 1:
                    u = u64.float().to(factor.device)
            else:
                for _ in range(ctx.ir_steps):
                    res = rhs_b - spd_sys @ u
                    du = _factor_solve(factor, res, inverse)
                    u = u + du

        grad_rhs = root[..., None] * u
        grad_visible = (grad_square * coef - grad_rhs) @ coef.mT
        grad_gate = (solved * (direction - visible @ grad_rhs)).sum(-1)
        unclamped = pre >= ctx.ridge_floor if ctx.ridge_floor == 1e-3 else pre > ctx.ridge_floor
        grad_pre = (
            -RIDGE * (grad_rhs * solved).sum((-2, -1)) * unclamped
            if ctx.fixed_ridge is None
            else grad_gate.new_zeros(pre.shape)
        )
        count = ctx.count
        grad_gate = grad_gate + grad_pre[..., None] * squares / ctx.ridge_width
        grad_kernel = grad_visible.new_zeros(kernel_shape)
        grad_kernel[..., :count, :count] = reduce_to(grad_visible * mask, (*kernel_shape[:-2], count, count))
        if ctx.fixed_ridge is None:
            grad_kernel[..., :count, :count].diagonal(dim1=-2, dim2=-1).add_(
                reduce_to(grad_pre[..., None] * gate / ctx.ridge_width, (*kernel_shape[:-2], count))
            )
        grad_gates = grad_gate.new_zeros(gates_shape)
        grad_gates[..., :count] = reduce_to(grad_gate * seen, (*gates_shape[:-1], count))
        grad_values = grad_rhs.new_zeros(values_shape)
        grad_values[..., :count, :] = reduce_to(grad_rhs * seen[..., None], (*values_shape[:-2], count, values_shape[-1]))
        grads = (
            grad_kernel.to(ctx.device, k_dtype),
            grad_gates.to(ctx.device, g_dtype),
            grad_values.to(ctx.device, v_dtype),
            None, None, None, None, None, None, None, None,
        )
        return grads[: len(ctx.needs_input_grad)]


def fp32_dual_solve_chunk(
    kernel: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    ends: torch.Tensor,
    count: int,
    *,
    fixed_ridge: float | None = None,
    ridge_width: int = KEYS,
    ridge_floor: float = 1e-12,
    content_weighted_vrms: bool = False,
    ir_steps: int = 1,
    residual_fp64: bool = True,
):
    coef, norm = FP32CholeskyIRDual.apply(
        kernel, gates, values, ends, count,
        ridge_width, ridge_floor, fixed_ridge,
        ir_steps, residual_fp64, True,
    )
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


@dataclass(frozen=True)
class FP32VariantDualBoard(VariantDualBoard):
    """VariantDualBoard that dispatches query kernels in `self.coef.dtype` (FP32 or FP64)."""

    @classmethod
    def join_variant(cls, boards: list["FP32VariantDualBoard"]) -> "FP32VariantDualBoard":
        base = DualBoard.join(boards)
        v_rms = None
        if boards[0].v_rms is not None:
            zero_v = boards[0].v_rms.new_zeros((1, *boards[0].v_rms.shape[1:]))
            v_rms = torch.cat([zero_v, *(b.v_rms for b in boards)])
        return cls(
            base.features, base.rows, base.coef, base.norm,
            kernel_mode=boards[0].kernel_mode, groups=boards[0].groups, tau=boards[0].tau,
            v_rms=v_rms, factors=None, roots=None, ratios=None, wiener_snr=None,
        )

    def __getitem__(self, index):
        if isinstance(index, int) or (torch.is_tensor(index) and index.dim() == 0):
            row = self.rows[index]
            written = dispatch_features(
                self.features[row].to(self.coef.dtype), kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau
            )
            return written.mT @ self.coef[index]
        sub = DualBoard.__getitem__(self, index)
        return FP32VariantDualBoard(
            sub.features, sub.rows, sub.coef, sub.norm,
            kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
            v_rms=None if self.v_rms is None else self.v_rms[index],
        )

    def read_full(self, depth: int, query_addr: torch.Tensor, indices: torch.Tensor, *, return_wiener: bool = False):
        address = self.features[self.rows[indices[:, -1]], depth]
        kernel = _dispatch_kernel_dtype(
            query_addr, address, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
            work_dtype=self.coef.dtype,
        )
        read = (kernel[..., None, :] @ self.coef[indices, depth]).squeeze(-2)
        norm = self.norm[indices, depth][..., None]
        v_rms = None if self.v_rms is None else self.v_rms[indices, depth][..., None].to(query_addr.dtype)
        if return_wiener:
            return read.to(query_addr.dtype), norm.to(query_addr.dtype), None, v_rms, None
        return read.to(query_addr.dtype), norm.to(query_addr.dtype), None, v_rms


def fp32_variant_prefix_tables(
    writes,
    ticks,
    *,
    kernel_mode: str = "multipole",
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    fixed_ridge: float | None = None,
    need_vrms: bool = False,
    content_weighted_vrms: bool = False,
    ir_steps: int = 1,
    residual_fp64: bool = False,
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
    if not count:
        shape = (len(ends), len(DEPTHS))
        z_coef = writes.values.new_zeros((*shape, 0, writes.values.shape[-1]), dtype=torch.float32)
        z_norm = writes.values.new_zeros(shape, dtype=torch.float32)
        z_vrms = writes.values.new_zeros(shape, dtype=torch.float32) if need_vrms else None
        board = FP32VariantDualBoard(
            writes.features[None], ends.new_zeros(len(ends)), z_coef, z_norm,
            kernel_mode=kernel_mode, groups=groups, tau=tau, v_rms=z_vrms,
        )
        return board, indices

    gates = writes.gates.float()
    values = writes.values.float()
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (writes.features, gates, values))
    gram_fn = lambda a: _dispatch_kernel_dtype(a, a, kernel_mode=kernel_mode, groups=groups, tau=tau, work_dtype=torch.float32)
    kernel = checkpoint(gram_fn, writes.features, use_reentrant=False, preserve_rng_state=False) if grad else gram_fn(writes.features)

    coefs, norms, vrms_list = [], [], []
    for start, stop, width in solve_chunks(stops, len(DEPTHS)):
        def fn(k, g, v, e, w=width):
            return fp32_dual_solve_chunk(
                k, g, v, e, w, fixed_ridge=fixed_ridge, content_weighted_vrms=content_weighted_vrms,
                ir_steps=ir_steps, residual_fp64=residual_fp64,
            )
        coef, norm, v_rms, _, _ = (
            checkpoint(fn, kernel, gates, values, ends[start:stop], use_reentrant=False, preserve_rng_state=False)
            if grad else fn(kernel, gates, values, ends[start:stop])
        )
        coefs.append(F.pad(coef, (0, 0, 0, count - width)))
        norms.append(norm)
        if need_vrms:
            vrms_list.append(v_rms)

    board = FP32VariantDualBoard(
        writes.features[None],
        ends.new_zeros(len(ends)),
        torch.cat(coefs),
        torch.cat(norms),
        kernel_mode=kernel_mode,
        groups=groups,
        tau=tau,
        v_rms=torch.cat(vrms_list) if need_vrms else None,
    )
    return board, indices


def _fp32_joined(deliveries, width: int, *, left: bool = False, spd: bool = True):
    boards, rows, offset = [], [], 1
    for board, indices in deliveries:
        boards.append(board)
        row = [i + offset for i in indices]
        padding = width - len(row)
        rows.append(([0] * padding + row) if left else (row + [row[-1]] * padding))
        offset += len(board)
    board = FP32VariantDualBoard.join_variant(boards)
    device = boards[0].rows.device
    return Delivery(board, host_tensor(rows, device) if spd else torch.tensor(rows, device=device))


def _fp32_primal_moments(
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
    width = variant_feature_width(kernel_mode, groups=groups)
    gram = addresses.new_zeros((width, width), dtype=torch.float32)
    moment = addresses.new_zeros((width, values.shape[-1]), dtype=torch.float32)
    mass = addresses.new_zeros((), dtype=torch.float32)
    v_energy = addresses.new_zeros((), dtype=torch.float32)
    v_energy2 = addresses.new_zeros((), dtype=torch.float32) if return_e2 else None
    e_diag = addresses.new_zeros((values.shape[-1],), dtype=torch.float32) if return_e_diag else None
    for start in range(0, addresses.shape[0], chunk_size):
        stop = min(start + chunk_size, addresses.shape[0])
        phi = dispatch_features(addresses[start:stop].float(), kernel_mode=kernel_mode, groups=groups, tau=tau)
        g = gates[start:stop].float()
        v = values[start:stop].float()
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


def _symmetric_fp64(gram: torch.Tensor) -> torch.Tensor:
    g64 = gram.double()
    return (g64 + g64.mT).mul_(0.5)


def _primal_ir_solve_with_factor(
    factor: torch.Tensor,
    gram: torch.Tensor,
    ridge: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ir_steps: int = 1,
    residual_fp64: bool = True,
) -> torch.Tensor:
    """Solve (G + ridge * I) X = rhs using FP32 Cholesky factor + iterative refinement."""
    half = torch.linalg.solve_triangular(factor, rhs.float(), upper=False)
    sol = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    if ir_steps > 0:
        if residual_fp64:
            g64 = _symmetric_fp64(gram)
            rhs64 = rhs.double()
            r64 = ridge.double()
            x64 = sol.double()
            for _ in range(ir_steps):
                res = (rhs64 - (g64 @ x64 + r64 * x64)).float()
                dh = torch.linalg.solve_triangular(factor, res, upper=False)
                dx = torch.linalg.solve_triangular(factor.mT, dh, upper=True)
                x64 = x64 + dx.double()
            return x64.to(rhs.dtype)
        g32 = 0.5 * (gram.float() + gram.float().mT)
        rhs32 = rhs.float()
        r32 = ridge.float()
        for _ in range(ir_steps):
            res = rhs32 - (g32 @ sol + r32 * sol)
            dh = torch.linalg.solve_triangular(factor, res, upper=False)
            dx = torch.linalg.solve_triangular(factor.mT, dh, upper=True)
            sol = sol + dx
    return sol.to(rhs.dtype)


class _FP32PrimalSolveIR(torch.autograd.Function):
    """Implicit-diff FP32 Cholesky+IR primal solve (G + ridge * I) W = H with zero FP32 Cholesky backward noise."""

    @staticmethod
    def forward(
        ctx,
        gram: torch.Tensor,
        moment: torch.Tensor,
        fixed_ridge: float | None,
        ridge_width: int,
        ridge_floor: float,
        ir_steps: int,
        residual_fp64: bool,
    ):
        g32 = 0.5 * (gram.detach().float() + gram.detach().float().mT)
        h32 = moment.detach().float()
        if fixed_ridge is not None:
            pre = g32.new_zeros(())
            ridge = g32.new_full((), float(fixed_ridge), dtype=torch.float32)
        else:
            pre = g32.diagonal(dim1=-2, dim2=-1).sum(-1) / ridge_width
            ridge = RIDGE * pre.clamp_min(ridge_floor)
        system = g32.clone()
        system.diagonal(dim1=-2, dim2=-1).add_(ridge)
        factor, info = torch.linalg.cholesky_ex(system, check_errors=False)
        used_fp64 = False
        if bool((info != 0).any().item()):
            FP32_IR_FALLBACKS["primal"] += 1
            used_fp64 = True
            g64 = _symmetric_fp64(gram.detach())
            if fixed_ridge is not None:
                ridge64 = g64.new_full((), float(fixed_ridge), dtype=torch.float64)
            else:
                pre64 = g64.diagonal(dim1=-2, dim2=-1).sum(-1) / ridge_width
                ridge64 = RIDGE * pre64.clamp_min(ridge_floor)
            sys64 = g64.clone()
            sys64.diagonal(dim1=-2, dim2=-1).add_(ridge64)
            factor = torch.linalg.cholesky(sys64)
            half = torch.linalg.solve_triangular(factor, moment.detach().double(), upper=False)
            table = torch.linalg.solve_triangular(factor.mT, half, upper=True).float()
            ridge = ridge64.float()
        else:
            table = _primal_ir_solve_with_factor(
                factor, gram.detach(), ridge, h32, ir_steps=ir_steps, residual_fp64=residual_fp64
            ).float()
        ctx.save_for_backward(gram.detach(), factor, table, ridge, pre)
        ctx.fixed_ridge = fixed_ridge
        ctx.ridge_width = ridge_width
        ctx.ridge_floor = ridge_floor
        ctx.ir_steps = ir_steps
        ctx.residual_fp64 = residual_fp64
        ctx.used_fp64 = used_fp64
        ctx.dtypes = (gram.dtype, moment.dtype)
        return table, factor.detach(), ridge

    @staticmethod
    def backward(ctx, grad_table, _grad_factor, grad_ridge):
        gram, factor, table, ridge, pre = ctx.saved_tensors
        g_dtype, h_dtype = ctx.dtypes
        if ctx.used_fp64:
            half = torch.linalg.solve_triangular(factor, grad_table.double(), upper=False)
            u = torch.linalg.solve_triangular(factor.mT, half, upper=True)
            w_ref = table.double()
        else:
            u = _primal_ir_solve_with_factor(
                factor, gram, ridge, grad_table.double(), ir_steps=ctx.ir_steps, residual_fp64=ctx.residual_fp64
            ).double()
            w_ref = table.double()
        grad_moment = u.to(h_dtype)
        grad_g_raw = -(u @ w_ref.mT)
        grad_gram = 0.5 * (grad_g_raw + grad_g_raw.mT)
        grad_r = -(u * w_ref).sum()
        if grad_ridge is not None:
            grad_r = grad_r + grad_ridge.double()
        if ctx.fixed_ridge is None and bool((pre > ctx.ridge_floor).item()):
            grad_gram.diagonal(dim1=-2, dim2=-1).add_(grad_r * (RIDGE / ctx.ridge_width))
        return grad_gram.to(g_dtype), grad_moment, None, None, None, None, None


class _FP32PrimalQuadFormIR(torch.autograd.Function):
    """Compute s_i = q_i^T (G + ridge * I)^{-1} q_i with FP32 Cholesky+IR and zero-solve exact backward."""

    @staticmethod
    def forward(
        ctx,
        q_phi: torch.Tensor,
        gram: torch.Tensor,
        ridge: torch.Tensor,
        factor: torch.Tensor,
        ir_steps: int,
        residual_fp64: bool,
    ):
        if factor.dtype == torch.float64:
            half = torch.linalg.solve_triangular(factor, q_phi.detach().double().mT, upper=False)
            u64 = torch.linalg.solve_triangular(factor.mT, half, upper=True)
        else:
            u64 = _primal_ir_solve_with_factor(
                factor, gram.detach(), ridge.detach(), q_phi.detach().double().mT,
                ir_steps=ir_steps, residual_fp64=residual_fp64,
            ).double()
        s = (q_phi.detach().double() * u64.mT).sum(dim=-1)
        ctx.save_for_backward(u64)
        ctx.dtypes = (q_phi.dtype, gram.dtype, ridge.dtype)
        return s.to(q_phi.dtype)

    @staticmethod
    def backward(ctx, grad_s):
        (u64,) = ctx.saved_tensors
        q_dtype, g_dtype, r_dtype = ctx.dtypes
        gs = grad_s.double()
        grad_q = (2.0 * gs[:, None] * u64.mT).to(q_dtype)
        grad_g = -((u64 * gs[None, :]) @ u64.mT)
        grad_g = 0.5 * (grad_g + grad_g.mT)
        grad_r = -(u64.square().sum(dim=0) * gs).sum()
        return grad_q, grad_g.to(g_dtype), grad_r.to(r_dtype), None, None, None


def _fp32_primal_solve(
    gram: torch.Tensor,
    moment: torch.Tensor,
    mass: torch.Tensor,
    v_energy: torch.Tensor,
    *,
    v_energy2: torch.Tensor | None = None,
    e_diag: torch.Tensor | None = None,
    fixed_ridge: float | None = None,
    ridge_width: int = KEYS,
    ridge_floor: float = 1e-12,
    ir_steps: int = 1,
    residual_fp64: bool = True,
):
    table, factor, ridge = _FP32PrimalSolveIR.apply(
        gram, moment, fixed_ridge, ridge_width, ridge_floor, ir_steps, residual_fp64
    )
    norm = safe_sqrt(table.square().sum((-2, -1)))
    if v_energy2 is not None:
        v_rms = safe_sqrt(v_energy2.float() / v_energy.float().clamp_min(1e-12))
    else:
        v_rms = safe_sqrt(v_energy.float() / mass.float().clamp_min(1e-12))
    if e_diag is not None:
        fit_diag = (moment.double() * table.double()).sum(dim=-2)
        wiener_snr = (fit_diag / e_diag.double().clamp_min(1e-12)).clamp(0.0, 1.0).float()
        return table, norm, factor, ridge, v_rms, wiener_snr, gram
    return table, norm, factor, ridge, v_rms, gram


class _ReplayPrimalRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prefix, addr, gates, values, query, return_wiener):
        ctx.prefix = prefix
        ctx.return_wiener = return_wiener
        ctx.save_for_backward(addr, gates, values, query)
        ctx.set_materialize_grads(False)
        return prefix._read(addr, gates, values, query, return_wiener, cache=None)

    @staticmethod
    def backward(ctx, *grad_outputs):
        addr, gates, values, query = ctx.saved_tensors
        prefix = ctx.prefix
        writes = (addr, gates, values)
        write_grads = [torch.zeros_like(t) for t in writes]
        query_grad = torch.zeros_like(query)
        stops = [group for group in prefix._stops() if group[0] != 0]
        zero = prefix._zero(addr, values)
        carry_grad = (None,) * len(zero)

        # Replay one causal interval at a time in reverse, carrying the adjoint of the
        # accumulated moments. Rebuild each boundary in the original summation order.
        for i in reversed(range(len(stops))):
            end, start_q, stop_q = stops[i]
            start = stops[i - 1][0] if i else 0
            carry = zero
            prev = 0
            for prev_end, _, _ in stops[:i]:
                carry = prefix._advance(carry, *(t[prev:prev_end] for t in writes))
                prev = prev_end
            carry = tuple(t.detach().requires_grad_() for t in carry)
            segment = tuple(t[start:end].detach().requires_grad_() for t in writes)
            q = query[start_q:stop_q].detach().requires_grad_()
            with torch.enable_grad():
                next_carry = prefix._advance(carry, *segment)
                read = prefix._read_solved(prefix._solve(next_carry), q, ctx.return_wiener)
                upstream = (*carry_grad, *(None if g is None else g[start_q:stop_q] for g in grad_outputs))
                active = [(out, grad) for out, grad in zip((*next_carry, *read), upstream, strict=True)
                          if grad is not None and out is not None and out.requires_grad]
                if active:
                    outputs, gradients = zip(*active, strict=True)
                    grads = torch.autograd.grad(outputs, (*carry, *segment, q), gradients, allow_unused=True)
                    del outputs, gradients
                else:
                    grads = (None,) * (len(carry) + 4)
            carry_grad = grads[:len(carry)]
            for dest, g in zip(write_grads, grads[len(carry):-1], strict=True):
                if g is not None:
                    dest[start:end] = g
            if grads[-1] is not None:
                query_grad[start_q:stop_q] = grads[-1]
            del next_carry, read, active, upstream
        return None, *write_grads, query_grad, None


@dataclass(frozen=True)
class FP32VariantPrimalPrefix(VariantPrimalPrefix):
    """Exact O(1) FP32 Cholesky+IR primal board reads (supports P2 leverage + Wiener SNR)."""

    ir_steps: int = 1
    residual_fp64: bool = True

    def read_full(self, depth: int, query_addr: torch.Tensor, *, return_wiener: bool = False):
        writes = self.writes
        inputs = (writes.features[depth], writes.gates[depth], writes.values[depth], query_addr)
        if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
            return _ReplayPrimalRead.apply(self, *inputs, return_wiener)
        return self._read(*inputs, return_wiener, cache=self.cache.setdefault(depth, {}))

    def _zero(self, addr, values):
        width = variant_feature_width(self.kernel_mode, groups=self.groups)
        shapes = [(width, width), (width, values.shape[-1]), (), ()]
        if self.content_weighted_vrms:
            shapes.append(())
        if self.need_wiener:
            shapes.append((values.shape[-1],))
        return tuple(addr.new_zeros(shape, dtype=torch.float32) for shape in shapes)

    def _advance(self, carry, addr, gates, values):
        delta = _fp32_primal_moments(
            addr, gates, values, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
            return_e2=self.content_weighted_vrms, return_e_diag=self.need_wiener,
        )
        return tuple(a + b for a, b in zip(carry, delta, strict=True))

    def _solve(self, carry):
        return _fp32_primal_solve(
            *carry[:4], v_energy2=carry[4] if self.content_weighted_vrms else None,
            e_diag=carry[-1] if self.need_wiener else None,
            fixed_ridge=self.fixed_ridge, ir_steps=self.ir_steps, residual_fp64=self.residual_fp64,
        )

    def _read_solved(self, solved, query, return_wiener):
        table, norm, factor, ridge, v_rms, *rest = solved
        q_phi = dispatch_features(
            query.to(table.dtype), kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
        )
        count = len(query)
        hit = None
        if self.need_hit:
            quad = _FP32PrimalQuadFormIR.apply(q_phi, rest[-1], ridge, factor, self.ir_steps, self.residual_fp64)
            hit = (q_phi.double().square().sum(dim=-1) - ridge.double() * quad.double()).clamp(0.0, 1.0)
            hit = hit[:, None].to(query.dtype)
        result = (
            (q_phi @ table).to(query.dtype), norm.to(query.dtype).expand(count, 1), hit,
            v_rms.to(query.dtype).expand(count, 1) if self.need_vrms else None,
        )
        if return_wiener:
            wiener = (rest[0].to(query.dtype).expand(count, -1) if self.need_wiener
                      else query.new_ones((count, table.shape[-1])))
            return (*result, wiener)
        return result

    def _stops(self):
        start = 0
        for end, group in groupby(self.ends):
            stop = start + sum(1 for _ in group)
            yield end, start, stop
            start = stop

    def _read(self, addr, gates, values, query, return_wiener, *, cache):
        carry = None
        prev_end = 0
        parts = [[] for _ in range(5 if return_wiener else 4)]
        for end, start, stop in self._stops():
            q = query[start:stop]
            if end == 0:
                single = q.new_zeros((len(q), 1))
                vector = q.new_zeros((len(q), values.shape[-1]))
                read = (vector, single, single if self.need_hit else None, single if self.need_vrms else None)
                if return_wiener:
                    read = (*read, vector)
            else:
                solved = cache.get(end) if cache is not None and end == self.ends[-1] else None
                if solved is None:
                    if carry is None:
                        carry = self._zero(addr, values)
                    carry = self._advance(carry, addr[prev_end:end], gates[prev_end:end], values[prev_end:end])
                    prev_end = end
                    solved = self._solve(carry)
                    if cache is not None and end == self.ends[-1]:
                        cache[end] = solved
                read = self._read_solved(solved, q, return_wiener)
            for part, tensor in zip(parts, read, strict=True):
                if tensor is not None:
                    part.append(tensor)
        return tuple(torch.cat(part, dim=0) if part else None for part in parts)

    def sized(self, width: int, *, left: bool = False):
        ends = (0,) * (width - len(self.ends)) + self.ends if left else self.ends + (self.ends[-1],) * (width - len(self.ends))
        return FP32VariantPrimalPrefix(
            self.writes, ends, self.kernel_mode, self.groups, self.tau,
            self.fixed_ridge, None, self.need_hit, self.need_vrms, self.need_wiener,
            self.content_weighted_vrms, self.cache, self.ir_steps, self.residual_fp64,
        )

    def last(self):
        return FP32VariantPrimalPrefix(
            self.writes, self.ends[-1:], self.kernel_mode, self.groups, self.tau,
            self.fixed_ridge, None, self.need_hit, self.need_vrms, self.need_wiener,
            self.content_weighted_vrms, self.cache, self.ir_steps, self.residual_fp64,
        )


@dataclass(frozen=True)
class FP32VariantSolvedBoard(VariantSolvedBoard):
    """Batched FP32 Cholesky+IR training board supporting P3 q+o multibeam and wide value_width."""

    ir_steps: int = 1
    residual_fp64: bool = True

    def read_rows(self, depth: int, hidden: torch.Tensor, query_address_fn, *, return_wiener: bool = False, query_address_fn_b2=None):
        width = max(w.features.shape[-2] for w in self.writes)
        if not width:
            vw = self.writes[0].values.shape[-1] if self.writes else VALUE_WIDTH
            z_val = hidden.new_zeros((*hidden.shape[:-1], vw), dtype=torch.float32)
            z_one = hidden.new_zeros((*hidden.shape[:-1], 1), dtype=torch.float32)
            vrms_z = z_one if self.need_vrms else None
            if query_address_fn_b2 is not None:
                return (z_val, z_val, z_one, None, vrms_z, None) if return_wiener else (z_val, z_val, z_one, None, vrms_z)
            return (z_val, z_one, None, vrms_z, None) if return_wiener else (z_val, z_one, None, vrms_z)

        addresses = torch.stack([
            F.pad(w.features[depth], (0, 0, 0, width - w.features.shape[-2])) for w in self.writes
        ])
        final = depth == len(DEPTHS) - 1
        reuse = final and bool(self.final_tables)

        def products(source, hidden_in):
            q_addr = query_address_fn(hidden_in)
            gram, kernel = _dispatch_gram_and_kernel_dtype(
                q_addr, source, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
                need_gram=not reuse, work_dtype=torch.float32,
            )
            if query_address_fn_b2 is not None:
                q_addr2 = query_address_fn_b2(hidden_in)
                _, kernel2 = _dispatch_gram_and_kernel_dtype(
                    q_addr2, source, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau,
                    need_gram=False, work_dtype=torch.float32,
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
            ]).float()
            values = torch.stack([
                F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2])) for w in self.writes
            ]).float()

        reads = []
        for i, chunk in enumerate(self.chunks):
            if reuse:
                if kernel_b2 is not None:
                    reads.append(recompute(lambda ch, k1, k2, *tb: self._chunk_read_full(ch, k1, *tb, kernel_b2=k2), chunk, kernel, kernel_b2, *self.final_tables[i]))
                else:
                    reads.append(recompute(self._chunk_read_full, chunk, kernel, *self.final_tables[i]))
                continue

            def run_solve(g_mat, gt, val, ends=chunk.ends, count=chunk.width):
                return fp32_dual_solve_chunk(
                    g_mat, gt, val, ends, count,
                    fixed_ridge=self.fixed_ridge,
                    content_weighted_vrms=self.content_weighted_vrms,
                    ir_steps=self.ir_steps,
                    residual_fp64=self.residual_fp64,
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
        vrms_t = stacked[pos] if self.need_vrms else None
        if self.need_vrms:
            pos += 1
        val2_t = stacked[pos] if query_address_fn_b2 is not None else None
        if query_address_fn_b2 is not None:
            return (val_t, val2_t, norm_t, None, vrms_t, None) if return_wiener else (val_t, val2_t, norm_t, None, vrms_t)
        return (val_t, norm_t, None, vrms_t, None) if return_wiener else (val_t, norm_t, None, vrms_t)


def _fp32_solve_chunks(stops, batch: int, value_width: int = VALUE_WIDTH):
    start = 0
    while start < len(stops):
        stop = start + 1
        while stop < len(stops):
            w = max(stops[stop], 1)
            if (stop + 1 - start) * max(w * w, w * value_width) * 4 * batch > SOLVE_BYTES:
                break
            stop += 1
        yield start, stop, max(stops[stop - 1], 1)
        start = stop


def _fp32_solved_delivery(
    jobs,
    width: int,
    device: torch.device,
    *,
    kernel_mode: str = "multipole",
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    fixed_ridge: float | None = None,
    need_vrms: bool = False,
    content_weighted_vrms: bool = False,
    ir_steps: int = 1,
    residual_fp64: bool = False,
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
    for start, stop, count in _fp32_solve_chunks(stops, len(writes), vw):
        matrix += (stop - start) * len(writes) * count**2 * 4
        rhs += (stop - start) * len(writes) * count * vw * 4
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
        FP32VariantSolvedBoard(
            writes, tuple(chunks), host_tensor(order, device), retain_solves,
            kernel_mode=kernel_mode, groups=groups, tau=tau,
            fixed_ridge=fixed_ridge, banded_frob_ridge=None,
            need_hit=False, need_vrms=need_vrms, need_wiener=False,
            content_weighted_vrms=content_weighted_vrms,
            keep_intermediates=keep_intermediates,
            ir_steps=ir_steps, residual_fp64=residual_fp64,
        ),
        None,
    )


class FP32VariantTaylorP4Runner(VariantTaylorP4Runner):
    """VariantTaylorP4Runner subclass using FP32 Cholesky+IR dual and primal solves (no pinned edits)."""

    def __init__(
        self,
        host,
        tokenizer,
        *,
        fp32_chol_ir: bool = True,
        fp32_ir_steps: int = 1,
        fp32_ir_residual_fp64: bool = False,
        disable_banded_ridge: bool = False,
        bounded_write_read: bool = False,
        bounded_write_read_arm: str | None = None,
        **kwargs,
    ):
        self.fp32_chol_ir = bool(fp32_chol_ir)
        self.fp32_ir_steps = int(fp32_ir_steps)
        self.fp32_ir_residual_fp64 = bool(fp32_ir_residual_fp64)
        self.bounded_write_read = bounded_write_read
        self.bounded_write_read_arm = bounded_write_read_arm
        if bounded_write_read_arm is not None and (
            not bounded_write_read or bounded_write_read_arm not in ("exact", "combined")
        ):
            raise ValueError("bounded write read arm requires bounded write read and must be exact or combined")
        super().__init__(host, tokenizer, **kwargs)
        if disable_banded_ridge:
            self.banded_frob_ridge = None
        if bounded_write_read and not (self.fp32_chol_ir and self.force_primal and self._banded_frob_ridge is None):
            raise ValueError("bounded write read requires the scalar-ridge FP32 primal route")
        if self.fp32_chol_ir and (self._banded_frob_ridge is not None or (self._need_hit and not self.force_primal)):
            raise ValueError(
                "FP32VariantTaylorP4Runner supports legacy dual squelch or force_primal P2 (disable_banded_ridge=True)"
            )

    def geometry(self):
        info = super().geometry()
        d = self.taylor_feature_width
        info["primal_state_bytes_per_depth"] = d * (d + self.board_value_width) * (4 if self.fp32_chol_ir else 8)
        info["fp32_chol_ir"] = self.fp32_chol_ir
        info["fp32_ir_steps"] = self.fp32_ir_steps if self.fp32_chol_ir else 0
        info["fp32_ir_residual_fp64"] = self.fp32_ir_residual_fp64 if self.fp32_chol_ir else False
        info["force_primal"] = bool(self.force_primal)
        if self.bounded_write_read:
            from shared_board.p4_variant_bounded_read import MAX_FAST_WRITES

            info["bounded_write_read_max_writes"] = MAX_FAST_WRITES
            if self.bounded_write_read_arm is not None:
                info["bounded_write_read_arm"] = self.bounded_write_read_arm
        return info

    def _primal_prefix(self, state, ticks):
        if not self.fp32_chol_ir:
            return super()._primal_prefix(state, ticks)
        ends, rows = prefix_ends(state, ticks)
        prefix = FP32VariantPrimalPrefix
        if self.bounded_write_read:
            from shared_board.p4_variant_bounded_read import BoundedWritePrimalPrefix

            prefix = BoundedWritePrimalPrefix
            if self.bounded_write_read_arm is not None:
                raise NotImplementedError("bounded_write_read_arm experimental arms are omitted in standalone shared-board")
        return prefix(
            state, tuple(ends[i] for i in rows),
            kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
            fixed_ridge=self.fixed_ridge, banded_frob_ridge=None,
            need_hit=self._need_hit, need_vrms=self._need_vrms, need_wiener=self._need_wiener,
            content_weighted_vrms=self.singleton_fix, ir_steps=self.fp32_ir_steps,
            residual_fp64=True,
        )

    def logits(self, ids, ticks, state=None):
        if not self.fp32_chol_ir or state is None or self._use_primal(state):
            return super().logits(ids, ticks, state=state)
        tokens = self.omega.new_tensor(ids, dtype=torch.long)[None]
        self.delivery = _fp32_joined(
            [fp32_variant_prefix_tables(
                state, ticks,
                kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge, need_vrms=self._need_vrms,
                content_weighted_vrms=self.singleton_fix,
                ir_steps=self.fp32_ir_steps, residual_fp64=self.fp32_ir_residual_fp64,
                spd=self.spd_solve,
            )],
            len(ticks), spd=self.spd_solve,
        )
        try:
            return self.query_forward(self.host, tokens, use_cache=False).logits[0].float()
        finally:
            self.delivery = None

    def _taylor_loss_from_writes(self, examples, streams, key, gate, value, *, output_limit):
        if not self.fp32_chol_ir:
            return super()._taylor_loss_from_writes(examples, streams, key, gate, value, output_limit=output_limit)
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
            delivery = _fp32_solved_delivery(
                deliveries, width, self.omega.device,
                kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge, need_vrms=self._need_vrms,
                content_weighted_vrms=self.singleton_fix,
                ir_steps=self.fp32_ir_steps, residual_fp64=self.fp32_ir_residual_fp64,
                keep_intermediates=self.keep_intermediates,
            )
        elif any(self._use_primal(s) for s in states):
            delivery = VariantPrimalDelivery(tuple(
                self._primal_prefix(state, ticks).sized(width)
                for state, ticks in zip(states, clocks, strict=True)
            ))
        else:
            deliveries = [
                fp32_variant_prefix_tables(
                    state, ticks,
                    kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
                    fixed_ridge=self.fixed_ridge, need_vrms=self._need_vrms,
                    content_weighted_vrms=self.singleton_fix,
                    ir_steps=self.fp32_ir_steps, residual_fp64=self.fp32_ir_residual_fp64,
                    spd=self.spd_solve,
                )
                for state, ticks in zip(states, clocks, strict=True)
            ]
            delivery = _fp32_joined(deliveries, width, spd=self.spd_solve)
        return self.batch_answer_loss(requests, targets, positions, delivery)

    def decode_tables(self, requests):
        if not self.fp32_chol_ir:
            return super().decode_tables(requests)
        pinned = self.wide_eval_prefill is not None
        active = [(stream, finish, state) for stream, finish, state in requests if state is not None]
        if self.self_whiten:
            active = [(stream, finish, self._augment_self_whiten(stream, state)) for stream, finish, state in active]
        if any(self._use_primal(state) for _, _, state in active):
            return [self._primal_prefix(state, (*stream.ticks[:-1], finish)) for stream, finish, state in active]
        tables = [
            fp32_variant_prefix_tables(
                state, (*stream.ticks[:-1], finish),
                kernel_mode=self.kernel_mode, groups=self.taylor_groups, tau=self.taylor_tau,
                fixed_ridge=self.fixed_ridge, need_vrms=self._need_vrms,
                content_weighted_vrms=self.singleton_fix,
                ir_steps=self.fp32_ir_steps, residual_fp64=self.fp32_ir_residual_fp64,
                spd=self.spd_solve, pinned=pinned,
            )
            for stream, finish, state in active
        ]
        if pinned:
            self.count_decode(tables=len(tables))
        return tables

    def cached_deliveries(self, tables, width):
        if not self.fp32_chol_ir or isinstance(tables[0], VariantPrimalPrefix):
            return super().cached_deliveries(tables, width)
        full = _fp32_joined(tables, width, left=True, spd=self.wide_eval_prefill is not None)
        last = full.indices[:, -1]
        return full, Delivery(full.board[last], torch.arange(len(last), device=last.device)[:, None])

    def merge_deliveries(self, deliveries):
        if not self.fp32_chol_ir or len(deliveries) == 1 or isinstance(deliveries[0], VariantPrimalDelivery):
            return super().merge_deliveries(deliveries)
        board = FP32VariantDualBoard.join_variant([d.board for d in deliveries])
        return Delivery(board, torch.arange(1, len(board), device=board.rows.device)[:, None])

    def recompute_delivery(self, tables, active, length):
        if not self.fp32_chol_ir or isinstance(tables[0], VariantPrimalPrefix):
            return super().recompute_delivery(tables, active, length)
        return _fp32_joined([tables[i] for i in active], length)
