"""Native P4 HYBRID capacity with the realistic task's causal multi-peer clock."""

import math
import os
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from shared_board.keep_intermediates import projection_contexts
from shared_board.p4_decode_timing import decode_span
from shared_board.p4_hybrid_ridge import PREFILL_TABLE_BYTES, HybridDelivery, PrefixRead, SharedPrefillTables
from shared_board.p4_realistic_runner import DEFAULT_READ_LIMITER_TAU, DEPTHS, SHAPE, VALUE_WIDTH, P4Runner, PerThread
from shared_board.ridge_primitives import KEYS, RIDGE, SOLVE_BYTES, DualBoard, basis, dual_solve, ridge_policy, safe_sqrt
from torch.utils.checkpoint import checkpoint

PORT_CAPACITY = {"multiplier": 100, "feature_seed": 12301}
T4_PORT_CAPACITY = {"multiplier": 20, "feature_seed": 12301}
PARAMETER_MULTIPLIER = 4
NATIVE_TRAINABLE_PARAMETERS = 4_935_196


def fourier_features(address, omega):
    """`P4Runner.features` after its projection: (…, KEYS) addresses to (…, 2·half) Fourier features."""
    angles = address @ omega
    return torch.cat((angles.cos(), angles.sin()), -1) / math.sqrt(omega.shape[-1])


@dataclass(frozen=True)
class DeltaBoard:
    matrix: torch.Tensor  # depth × Fourier coordinates × value width

    def read(self, depth, query):
        return query.float() @ self.matrix[depth], torch.linalg.vector_norm(self.matrix[depth])

    def update(self, chunks, omega):
        correction = gate_sum = None
        for addresses, values, gates in chunks:
            keys = fourier_features(addresses.float(), omega.float())
            error = values.float() - keys @ self.matrix
            delta = keys.mT @ (gates[..., None] * error)
            mass = gates.sum(dim=1)
            correction = delta if correction is None else correction + delta
            gate_sum = mass if gate_sum is None else gate_sum + mass
        if correction is None:
            return self
        return DeltaBoard(self.matrix + correction / gate_sum.clamp_min(1)[:, None, None])


@dataclass(frozen=True)
class AddressBoard(DualBoard):
    """`DualBoard` whose `features` holds each write's (…, KEYS) address; reads expand them to Fourier features."""
    omega: torch.Tensor = None

    @classmethod
    def of(cls, board, omega):
        return cls(board.features, board.rows, board.coef, board.norm, omega)

    def expanded(self):
        return DualBoard(fourier_features(self.features, self.omega), self.rows, self.coef, self.norm)

    def __getitem__(self, index):
        if isinstance(index, int) or torch.is_tensor(index) and index.dim() == 0:
            return self.table(index)
        return AddressBoard.of(DualBoard.__getitem__(self, index), self.omega)

    @torch.no_grad()
    def table(self, index):
        return self.expanded().table(index)

    def read(self, depth, query, indices):
        address = self.features[self.rows[indices[:, -1]], depth]
        written = fourier_features(address, self.omega[depth]).double()
        kernel = query.double() @ written.mT
        read = (kernel[..., None, :] @ self.coef[indices, depth]).squeeze(-2)
        return read.to(query.dtype), self.norm[indices, depth][..., None].to(query.dtype)


COMPILE_BACKEND = "inductor"
COMPILE_RECOMPILE_LIMIT = 16


def host_rms_norm(x, weight, eps):
    """Gemma3RMSNorm.forward as a free function, so one compiled graph serves every norm module."""
    output = x.float()
    output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


def compiled_graphs():
    """Graphs Dynamo has compiled in this process (each recompile adds one)."""
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


@dataclass(frozen=True)
class Delivery:
    board: DualBoard
    indices: torch.Tensor


def host_tensor(values, device, dtype=torch.long):
    """A host list on `device` without a stream sync: a pinned, non-blocking copy on CUDA."""
    tensor = torch.tensor(values, dtype=dtype)
    return tensor.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else tensor.to(device)


def symmetric_gram(features):
    """F Fᵀ, bitwise, whose backward is one matmul, (G + Gᵀ) F, where the generic bmm backward takes two.
    Built from ops that save only `features`, so checkpoint recompute stops before the gram matmul (a custom
    autograd Function packs its saved tensors after its forward, so recompute would rerun the matmul)."""
    half = features @ features.detach().mT
    both = half + half.mT
    return half.detach() + (both - both.detach())


class QuadraticForm(torch.autograd.Function):
    """Σ c∘(K c) per batch for a symmetric K, reusing the forward's K c in backward: d/dc = 2 g K c, d/dK = g c cᵀ.
    The generic backward recomputes K (g c), a second (n × n)(n × values) matmul."""

    @staticmethod
    def forward(ctx, kernel, coefficient):
        product = kernel @ coefficient
        ctx.save_for_backward(coefficient, product)
        return (coefficient * product).sum((-2, -1))

    @staticmethod
    def backward(ctx, grad):
        coefficient, product = ctx.saved_tensors
        grad = grad[..., None, None]
        kernel = (grad * coefficient) @ coefficient.mT if ctx.needs_input_grad[0] else None
        return kernel, 2 * grad * product


def reduce_to(grad, shape):
    """Sum a broadcast gradient back to `shape`."""
    if lead := grad.dim() - len(shape):
        grad = grad.sum(tuple(range(lead)))
    if dims := tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1):
        grad = grad.sum(dims, keepdim=True)
    return grad


class LeadingSolve(torch.autograd.Function):
    """`leading_solve` in one autograd node: the same FP64 LU forward, and a hand-written backward that reuses the
    forward's LU factors (adjoint `lu_solve`) instead of ~35 recorded ops per chunk. Everything backward needs goes
    through `save_for_backward`, so an enclosing non-reentrant checkpoint still drops and recomputes it.

    With g' = gates·s, A = K∘(s g'ᵀ) + rI, r = RIDGE·max(Σ g'K_jj / KEYS, 1e-12), X = A⁻¹(v·s), C = g'·X and
    q = Σ C∘(K∘s sᵀ)C, given Ĉ and q̂: D = Ĉ + q̂(VC + VᵀC), X̂ = g'·D, B̂ = A⁻ᵀX̂, Â = −B̂Xᵀ, then
    K̂ = (q̂CCᵀ + Â∘g'ᵀ)∘s sᵀ + diag(r̂ g'/KEYS), ĝ' = ΣX∘D + Σᵢ Â∘V + r̂ K_jj/KEYS with r̂ = RIDGE·tr Â unclamped."""

    @staticmethod
    def forward(ctx, kernel, gates, values, ends, count, ridge_width=KEYS, ridge_floor=1e-12):
        shapes = kernel.shape, gates.shape, values.shape
        kernel, gates, values = kernel[..., :count, :count], gates[..., :count], values[..., :count, :]
        squares = kernel.diagonal(dim1=-2, dim2=-1)
        ends = ends[:, None] if ends.ndim == 1 else ends
        seen = (torch.arange(count, device=kernel.device) < ends[..., None]).to(kernel.dtype)
        gate = gates * seen
        pre = (gate * squares).sum(-1) / ridge_width
        mask = seen[..., :, None] * seen[..., None, :]
        visible = kernel * mask
        eye = torch.eye(count, dtype=kernel.dtype, device=kernel.device)
        system = visible * gate[..., None, :] + RIDGE * pre.clamp_min(ridge_floor)[..., None, None] * eye
        # `linalg.solve_ex` factors the transpose (its column-major view) and solves the adjoint; so does this.
        factor, pivots, _ = torch.linalg.lu_factor_ex(system.mT)
        solved = torch.linalg.lu_solve(factor, pivots, values * seen[..., None], adjoint=True)
        coefficient = gate[..., None] * solved
        product = visible @ coefficient
        square = (coefficient * product).sum((-2, -1))
        ctx.save_for_backward(squares, seen, gate, pre, mask, visible, factor, pivots, solved, coefficient,
                              product, square)
        ctx.shapes, ctx.count = shapes, count
        ctx.ridge_width, ctx.ridge_floor = ridge_width, ridge_floor
        return coefficient, safe_sqrt(square)

    @staticmethod
    def backward(ctx, grad_coefficient, grad_norm):
        squares, seen, gate, pre, mask, visible, factor, pivots, solved, coefficient, product, square = (
            ctx.saved_tensors)
        (kernel_shape, gates_shape, values_shape), count = ctx.shapes, ctx.count
        with torch.enable_grad():
            leaf = square.detach().requires_grad_()
            grad_square, = torch.autograd.grad(safe_sqrt(leaf), leaf, grad_norm)
        grad_square = grad_square[..., None, None]
        direction = grad_coefficient + grad_square * (product + visible.mT @ coefficient)
        grad_visible = grad_square * (coefficient @ coefficient.mT)
        grad_gate = (solved * direction).sum(-1)
        grad_rhs = torch.linalg.lu_solve(factor, pivots, gate[..., None] * direction)
        grad_system = -grad_rhs @ solved.mT
        grad_visible = grad_visible + grad_system * gate[..., None, :]
        grad_gate = grad_gate + (grad_system * visible).sum(-2)
        width, floor = ctx.ridge_width, ctx.ridge_floor
        unclamped = pre >= floor if floor == 1e-3 else pre > floor
        grad_pre = RIDGE * grad_system.diagonal(dim1=-2, dim2=-1).sum(-1) * unclamped
        grad_gate = grad_gate + grad_pre[..., None] * squares / width
        grad_kernel = grad_visible.new_zeros(kernel_shape)
        grad_kernel[..., :count, :count] = reduce_to(grad_visible * mask, (*kernel_shape[:-2], count, count))
        grad_kernel[..., :count, :count].diagonal(dim1=-2, dim2=-1).add_(
            reduce_to(grad_pre[..., None] * gate / width, (*kernel_shape[:-2], count)))
        grad_gates = grad_gate.new_zeros(gates_shape)
        grad_gates[..., :count] = reduce_to(grad_gate * seen, (*gates_shape[:-1], count))
        grad_values = grad_rhs.new_zeros(values_shape)
        grad_values[..., :count, :] = reduce_to(grad_rhs * seen[..., None], (*values_shape[:-2], count,
                                                                              values_shape[-1]))
        return (grad_kernel, grad_gates, grad_values, None, None, None, None)[:len(ctx.needs_input_grad)]


class LeadingCholesky(torch.autograd.Function):
    """`leading_solve` SPD Cholesky in one autograd node: cuSOLVER potrfBatched + cuBLAS trsmBatched (zero MAGMA
    host syncs, 2x fewer factorization FLOPs than LU) and a hand-written backward reusing the Cholesky factor L
    and forward product K·C via X = (V - K·C)/r."""

    @staticmethod
    def forward(ctx, kernel, gates, values, ends, count, ridge_width=KEYS, ridge_floor=1e-12):
        shapes = kernel.shape, gates.shape, values.shape
        kernel, gates, values = kernel[..., :count, :count], gates[..., :count], values[..., :count, :]
        squares = kernel.diagonal(dim1=-2, dim2=-1)
        ends = ends[:, None] if ends.ndim == 1 else ends
        seen = (torch.arange(count, device=kernel.device) < ends[..., None]).to(kernel.dtype)
        gate = gates * seen
        root = gates.clamp_min(0.0).sqrt() * seen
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
        coefficient = root[..., None] * w
        product = visible @ coefficient
        square = (coefficient * product).sum((-2, -1))
        solved = (rhs - product) / ridge[..., None, None]
        ctx.save_for_backward(squares, seen, gate, root, pre, mask, visible, factor, solved, coefficient,
                              product, square)
        ctx.shapes, ctx.count = shapes, count
        ctx.ridge_width, ctx.ridge_floor = ridge_width, ridge_floor
        return coefficient, safe_sqrt(square)

    @staticmethod
    def backward(ctx, grad_coefficient, grad_norm):
        squares, seen, gate, root, pre, mask, visible, factor, solved, coefficient, product, square = (
            ctx.saved_tensors)
        (kernel_shape, gates_shape, values_shape), count = ctx.shapes, ctx.count
        with torch.enable_grad():
            leaf = square.detach().requires_grad_()
            grad_square, = torch.autograd.grad(safe_sqrt(leaf), leaf, grad_norm)
        grad_square = grad_square[..., None, None]
        direction = grad_coefficient + (2.0 * grad_square) * product
        half_b = torch.linalg.solve_triangular(factor, root[..., None] * direction, upper=False)
        u = torch.linalg.solve_triangular(factor.mT, half_b, upper=True)
        grad_rhs = root[..., None] * u
        grad_visible = (grad_square * coefficient - grad_rhs) @ coefficient.mT
        grad_gate = (solved * (direction - visible @ grad_rhs)).sum(-1)
        width, floor = ctx.ridge_width, ctx.ridge_floor
        unclamped = pre >= floor if floor == 1e-3 else pre > floor
        grad_pre = -RIDGE * (grad_rhs * solved).sum((-2, -1)) * unclamped
        grad_gate = grad_gate + grad_pre[..., None] * squares / width
        grad_kernel = grad_visible.new_zeros(kernel_shape)
        grad_kernel[..., :count, :count] = reduce_to(grad_visible * mask, (*kernel_shape[:-2], count, count))
        grad_kernel[..., :count, :count].diagonal(dim1=-2, dim2=-1).add_(
            reduce_to(grad_pre[..., None] * gate / width, (*kernel_shape[:-2], count)))
        grad_gates = grad_gate.new_zeros(gates_shape)
        grad_gates[..., :count] = reduce_to(grad_gate * seen, (*gates_shape[:-1], count))
        grad_values = grad_rhs.new_zeros(values_shape)
        grad_values[..., :count, :] = reduce_to(grad_rhs * seen[..., None], (*values_shape[:-2], count,
                                                                              values_shape[-1]))
        return (grad_kernel, grad_gates, grad_values, None, None, None, None)[:len(ctx.needs_input_grad)]


def leading_solve(kernel, gates, values, ends, features, count, omega=None, spd=False, fused=False, reuse=False,
                  pheromone_ridge=False):
    """`dual_solve` for prefixes whose ends are all at most `count`: the system it would mask to zero is cut.

    With `spd`, (K G + rI) x = v, coef = G x is solved as (G½ K G½ + rI) w = G½ v, coef = G½ w: the same system,
    symmetric positive definite (every eigenvalue at least r > 0). On CUDA, batched `cholesky_ex` is cusolver
    potrfBatched and batched `solve_triangular` (n <= 512) is cuBLAS trsmBatched, neither host-synchronizing,
    where batched LU and `cholesky_solve` go to MAGMA, which synchronizes the device on every call.

    `fused` (LU path) builds the same system in fewer ops: the 0/1 masks multiply exactly, so K·(s sᵀ)·g equals
    K·(s gᵀ) with g = gates·s, the ridge is added on the diagonal in place, and coef is zero off the visible writes,
    so coefᵀ(K∘s sᵀ)coef equals coefᵀ K coef. Bitwise equal on CPU, with fewer backward nodes.

    With `reuse`, the norm's quadratic form reuses its forward product in backward (`QuadraticForm`): the kernel is a
    gram, so symmetric, and the same FP64 value and gradient to rounding with one (n × n)(n × values) matmul fewer."""
    feature_width = features.shape[-1] if omega is None else 2 * omega.shape[-1]
    ridge_width, ridge_floor = ridge_policy(KEYS, feature_width, pheromone_ridge)
    if fused == "function" and spd and feature_width >= count:
        return LeadingCholesky.apply(kernel, gates.double(), values.double(), ends, count, ridge_width, ridge_floor)
    if fused == "function" and not spd and feature_width >= count:
        return LeadingSolve.apply(kernel, gates.double(), values.double(), ends, count, ridge_width, ridge_floor)
    kernel, gates, values, features = kernel[..., :count, :count], gates[..., :count], values[..., :count, :], features[..., :count, :]
    squares = kernel.diagonal(dim1=-2, dim2=-1)
    eye = torch.eye(count, dtype=kernel.dtype, device=kernel.device)
    ends = ends[:, None] if ends.ndim == 1 else ends
    seen = (torch.arange(count, device=kernel.device) < ends[..., None]).to(kernel.dtype)
    gate = gates * seen
    ridge = RIDGE * ((gate * squares).sum(-1) / ridge_width).clamp_min(ridge_floor)
    if spd:
        visible = kernel * (seen[..., :, None] * seen[..., None, :])
        root = gates.clamp_min(1e-300).sqrt() * seen
        factor, info = torch.linalg.cholesky_ex(
            root[..., :, None] * visible * root[..., None, :] + ridge[..., None, None] * eye)
        torch._assert_async((info == 0).all())
        half = torch.linalg.solve_triangular(factor, root[..., None] * values * seen[..., None], upper=False)
        coefficient = root[..., None] * torch.linalg.solve_triangular(factor.mT, half, upper=True)
    else:
        if fused:
            visible = kernel
            system = kernel * (seen[..., :, None] * gate[..., None, :])
            system.diagonal(dim1=-2, dim2=-1).add_(ridge[..., None])
        else:
            visible = kernel * (seen[..., :, None] * seen[..., None, :])
            system = visible * gate[..., None, :] + ridge[..., None, None] * eye
        solved, _ = torch.linalg.solve_ex(system, values * seen[..., None])
        coefficient = gate[..., None] * solved
    if (features.shape[-1] if omega is None else 2 * omega.shape[-1]) < count:
        features = features if omega is None else fourier_features(features, omega)
        square = (features.double().mT @ coefficient).square().sum((-2, -1))
    else:
        square = (QuadraticForm.apply(visible, coefficient) if reuse
                  else (coefficient * (visible @ coefficient)).sum((-2, -1)))
    return coefficient, safe_sqrt(square)


def gram(features, omega=None):
    features = (features if omega is None else fourier_features(features, omega)).double()
    return features @ features.mT


def solve_chunks(stops, batch):
    start = 0
    while start < len(stops):
        stop = start + 1
        while stop < len(stops) and (stop + 1 - start) * max(stops[stop], 1) ** 2 * 8 * batch <= SOLVE_BYTES:
            stop += 1
        yield start, stop, max(stops[stop - 1], 1)
        start = stop


def truncated_dual_solve(features, gates, values, ends, omega=None, *, stops=None, spd=False, fused=False,
                         pheromone_ridge=False):
    """`dual_solve` with each chunk of prefixes solved on its leading writes only, one checkpointed chunk at a time.

    A prefix's system is block diagonal: its visible writes, then ridge·I on writes it cannot see, whose right-hand
    side is zero. Solving the leading block alone gives the same coefficients and gradients (zero past the end) in
    about a quarter of the FP64 work, and checkpointing each chunk keeps one chunk's systems in memory in backward.
    """
    count = features.shape[-2]
    if not count:
        shape = (len(ends), *gates.shape[:-1])
        return values.new_zeros((*shape, 0, values.shape[-1]), dtype=torch.float64), values.new_zeros(
            shape, dtype=torch.float64)
    gates, values = gates.double(), values.double()
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (features, gates, values))
    # Recomputing the FP64 gram in backward saves only the FP32 features, not their (depths, D, writes) FP64 copy.
    kernel = (checkpoint(gram, features, omega, use_reentrant=False, preserve_rng_state=False) if grad
              else gram(features, omega))
    stops = ends.tolist() if stops is None else stops
    coefficients, norms = [], []
    for start, stop, width in solve_chunks(stops, len(DEPTHS)):
        args = (kernel, gates, values, ends[start:stop], features, width, omega, spd, fused, False, pheromone_ridge)
        coefficient, norm = (checkpoint(leading_solve, *args, use_reentrant=False, preserve_rng_state=False)
                             if grad else leading_solve(*args))
        coefficients.append(torch.nn.functional.pad(coefficient, (0, 0, 0, count - width)))
        norms.append(norm)
    return torch.cat(coefficients), torch.cat(norms)


def prefix_ends(writes, ticks):
    """The distinct visible-write counts of `ticks` on `writes`' clock, and each tick's index into them."""
    clock = writes.ticks
    if isinstance(clock, torch.Tensor):
        clock = clock.tolist()
    visible = [bisect_left(clock, tick) for tick in ticks]
    ends = sorted(set(visible))
    positions = {end: i for i, end in enumerate(ends)}
    return ends, [positions[end] for end in visible]


@dataclass(frozen=True)
class ReadChunk:
    width: int
    ends: torch.Tensor
    tokens: torch.Tensor
    rows: torch.Tensor
    prefixes: torch.Tensor
    fused: bool = False

    def read(self, kernel, coefficient, norm):
        # Bound the transient per-token gather, including repeated reads at the final prefix; `fused` allows 4x,
        # which usually takes a chunk's tokens in one gather and one bmm.
        block = max(1, SOLVE_BYTES * (4 if self.fused else 1) // (8 * self.width * VALUE_WIDTH))
        values, bounds = [], []
        for tokens, rows, prefixes in zip(*(x.split(block) for x in (self.tokens, self.rows, self.prefixes)),
                                          strict=True):
            value = kernel[tokens, :self.width].unsqueeze(1) @ coefficient[prefixes, rows]
            values.append(value.squeeze(1).float())
            bounds.append(norm[prefixes, rows, None].float())
        return torch.cat(values), torch.cat(bounds)


def recompute(function, *args):
    if os.environ.get("REA_NO_CHECKPOINT") == "1":
        return function(*args)
    return (checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled() else function(*args))


@dataclass(frozen=True)
class SolvedBoard:
    """Each chunk batches all requests; only the final depth's coefficient chunks are shared across landings."""
    writes: tuple
    omega: torch.Tensor
    chunks: tuple
    order: torch.Tensor
    retain_solves: bool
    fused: bool = False
    final_tables: list = field(default_factory=list)
    spd: bool = False
    gram_reuse: bool = False
    keep_intermediates: bool = False
    pheromone_ridge: bool = False

    def read_rows(self, depth, hidden, query_features=None):
        width = max(w.features.shape[-2] for w in self.writes)
        if not width:
            return (hidden.new_zeros((*hidden.shape[:-1], VALUE_WIDTH), dtype=torch.float32),
                    hidden.new_zeros((*hidden.shape[:-1], 1), dtype=torch.float32))
        addresses = torch.stack([F.pad(w.features[depth], (0, 0, 0, width - w.features.shape[-2]))
                                 for w in self.writes])
        omega = self.omega[depth]
        final = depth == len(DEPTHS) - 1
        reuse = final and bool(self.final_tables)

        def products(source, hidden):
            written = fourier_features(source, omega).double()
            query = hidden if query_features is None else query_features(hidden)
            kernel = (query.double() @ written.mT).flatten(0, 1)
            if reuse:
                return None, kernel
            return (symmetric_gram(written) if self.gram_reuse else written @ written.mT), kernel

        if self.keep_intermediates and torch.is_grad_enabled():
            gram, kernel = checkpoint(products, addresses, hidden, use_reentrant=False, preserve_rng_state=False,
                                      context_fn=projection_contexts)
        else:
            gram, kernel = recompute(products, addresses, hidden)
        if not reuse:
            gates = torch.stack([F.pad(w.gates[depth], (0, width - w.gates.shape[-1]))
                                 for w in self.writes]).double()
            values = torch.stack([F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2]))
                                  for w in self.writes]).double()
        reads = []
        for i, chunk in enumerate(self.chunks):
            if reuse:
                reads.append(recompute(chunk.read, kernel, *self.final_tables[i]))
                continue
            args = (gram, gates, values, chunk.ends, addresses, chunk.width, omega, self.spd, self.fused,
                    self.gram_reuse, self.pheromone_ridge)
            if final or self.retain_solves:
                tables = (leading_solve(*args) if self.retain_solves else recompute(leading_solve, *args))
                if final:
                    self.final_tables.append(tables)
                reads.append(recompute(chunk.read, kernel, *tables))
            else:
                def solve_read(kernel, *args, chunk=chunk):
                    return chunk.read(kernel, *leading_solve(*args))

                reads.append(recompute(solve_read, kernel, *args))
        return tuple(torch.cat(parts)[self.order].reshape(*hidden.shape[:-1], -1)
                     for parts in zip(*reads, strict=True))


def solved_delivery(jobs, width, omega, spd=False, fused=False, gram_reuse=False, *, keep_intermediates=False,
                    pheromone_ridge=False):
    """`joined` for `SolvedBoard`: jobs are (writes, ends, indices) per request, right-padded with the last prefix."""
    writes, ends, indices = zip(*jobs, strict=True)
    prefix_count = max(map(len, ends))
    schedule = tuple(zip(*(e + [e[-1]] * (prefix_count - len(e)) for e in ends), strict=True))
    stops = [max(ends) for ends in schedule]
    matrix, rhs = 0, 0
    order = [0] * (len(writes) * width)
    chunks, placed = [], 0
    tensor = ((lambda values: host_tensor(values, omega.device)) if spd
              else (lambda values: torch.tensor(values, dtype=torch.long, device=omega.device)))
    for start, stop, count in solve_chunks(stops, len(writes)):
        matrix += (stop - start) * len(writes) * count**2 * 8
        rhs += (stop - start) * len(writes) * count * VALUE_WIDTH * 8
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
        chunks.append(ReadChunk(count, tensor(schedule[start:stop]), tensor(tokens), tensor(rows), tensor(local), fused))
    retain_solves = len(DEPTHS) * (6 * matrix + 8 * rhs) <= SOLVE_BYTES
    return Delivery(SolvedBoard(writes, omega, tuple(chunks), tensor(order), retain_solves, spd=spd, fused=fused,
                                gram_reuse=gram_reuse, keep_intermediates=keep_intermediates,
                                pheromone_ridge=pheromone_ridge), None)


def prefix_tables(writes, ticks, *, truncated=False, omega=None, spd=False, fused=False, pinned=False,
                  pheromone_ridge=False):
    """Prefix boards of `writes`; with `omega`, `writes.features` are addresses (truncated solve only)."""
    stops, indices = prefix_ends(writes, ticks)
    ends = (host_tensor(stops, writes.features.device) if spd or pinned
            else writes.features.new_tensor(stops, dtype=torch.long))
    args = (writes.features, writes.gates, writes.values, ends)
    if omega is not None:
        coef, norm = truncated_dual_solve(*args, omega=omega, stops=stops, spd=spd, fused=fused,
                                         pheromone_ridge=pheromone_ridge)
        return AddressBoard(writes.features[None], ends.new_zeros(len(ends)), coef, norm, omega), indices
    if truncated:
        coef, norm = truncated_dual_solve(*args, stops=stops, spd=spd, fused=fused,
                                         pheromone_ridge=pheromone_ridge)
    elif torch.is_grad_enabled() and writes.features.requires_grad:
        coef, norm = checkpoint(dual_solve, *args, use_reentrant=False, preserve_rng_state=False,
                                pheromone_ridge=pheromone_ridge)
    else:
        coef, norm = dual_solve(*args, pheromone_ridge=pheromone_ridge)
    return DualBoard(writes.features[None], ends.new_zeros(len(ends)), coef, norm), indices


def joined(deliveries, width, *, left=False, spd=False):
    boards, rows, offset = [], [], 1
    for board, indices in deliveries:
        boards.append(board)
        row = [i + offset for i in indices]
        padding = width - len(row)
        rows.append(([0] * padding + row) if left else (row + [row[-1]] * padding))
        offset += len(board)
    # Padded writes of an address board expand to nonzero features, but their coefficients are zero.
    board = DualBoard.join(boards)
    if isinstance(boards[0], AddressBoard):
        board = AddressBoard.of(board, boards[0].omega)
    device = boards[0].rows.device
    return Delivery(board, host_tensor(rows, device) if spd else torch.tensor(rows, device=device))


@dataclass(frozen=True)
class CausalWrites:
    ticks: tuple[int, ...]
    features: torch.Tensor
    values: torch.Tensor
    gates: torch.Tensor

    def empty(self):
        return CausalWrites((), self.features[:, :0], self.values[:, :0], self.gates[:, :0])


def merge_writes(streams, blocks, *, spd=False):
    ticks = [tick for stream in streams for tick in stream.ticks[1:]]
    order = sorted(range(len(ticks)), key=ticks.__getitem__)
    key, gate, value = (torch.cat(parts, dim=1) for parts in zip(*blocks, strict=True))
    with decode_span("writer_index_h2d"):
        index = host_tensor(order, key.device) if spd else key.new_tensor(order, dtype=torch.long)
    return CausalWrites(tuple(ticks[i] for i in order), key[:, index], value[:, index], gate[:, index])


class CapacityP4Runner(P4Runner):
    shared_prefill_tables = PerThread()
    write_addresses = PerThread(False)

    @contextmanager
    def reuse_write_tables(self, batches, *, byte_limit=PREFILL_TABLE_BYTES):
        def rows(requests):
            for stream, finish, writes in requests:
                if writes is None:
                    continue
                ends, _ = prefix_ends(writes, (*stream.ticks[:-1], finish))
                yield writes, tuple(ends)

        previous = self.shared_prefill_tables
        shared = SharedPrefillTables.for_batches((tuple(rows(reqs)) for reqs in batches), byte_limit,
                                                 2 * self.omega.shape[-1], VALUE_WIDTH)
        self.shared_prefill_tables = shared
        try:
            yield shared
        finally:
            self.shared_prefill_tables = previous
            shared.remaining.clear()
            shared.tables.clear()

    def __init__(self, host, tokenizer, *, read_floor, write_gate_start, port_capacity=PORT_CAPACITY,
                 pheromone_ridge=False, vsa_ngram_keys=False,
                 limiter_tau: float | None = DEFAULT_READ_LIMITER_TAU):
        super().__init__(host, tokenizer, read_floor=read_floor, write_gate_start=write_gate_start,
                         pheromone_ridge=pheromone_ridge, vsa_ngram_keys=vsa_ngram_keys,
                         limiter_tau=limiter_tau)
        if port_capacity not in (PORT_CAPACITY, T4_PORT_CAPACITY):
            raise ValueError("unregistered realistic HYBRID capacity")
        self.truncated_board = False
        self.write_addresses = False
        self.solve_on_read = False
        self.fused_board = False
        self.compile_norms = False
        self.compiled_inject = None
        self.spd_solve = False
        self.gram_reuse = False
        self.keep_intermediates = False
        self.bounded_ridge = False
        self.reuse_decode_tables = False
        self.hoist_dual_prefixes = False
        self.port_capacity = port_capacity.copy()
        self.omega = basis(**self.port_capacity)
        geometry = self.geometry()
        multiplier = self.port_capacity["multiplier"]
        if (geometry["state_shape"], geometry["key_coordinates_per_depth"], geometry["value_width"],
                geometry["parameter_multiplier"]) != (
                    [32 * multiplier, 1024], 256 * multiplier, 128, PARAMETER_MULTIPLIER):
            raise ValueError(f"unexpected HYBRID geometry: {geometry}")
        if host.config.hidden_size == 640 and geometry["trainable_parameters"] != NATIVE_TRAINABLE_PARAMETERS:
            raise ValueError(f"unexpected HYBRID parameter count: {geometry}")

    def features(self, raw, depth, project, cue=None):
        if self.write_addresses:
            return self.address(raw, project, cue)
        # The 100x angles are (…, 12800) per token; with the truncated board they are recomputed in backward.
        if self.truncated_board and torch.is_grad_enabled() and os.environ.get("REA_NO_CHECKPOINT") != "1":
            return checkpoint(super().features, raw, depth, project, cue, use_reentrant=False, preserve_rng_state=False)
        return super().features(raw, depth, project, cue)

    def geometry(self):
        feature_width = 2 * self.omega.shape[-1]
        multiplier = feature_width // KEYS
        ridge_denominator, ridge_clamp = ridge_policy(KEYS, feature_width, self.pheromone_ridge)
        return {
            "state_shape": [SHAPE[0] * multiplier, SHAPE[1]],
            "port_capacity": self.port_capacity.copy(),
            "key_coordinates_per_depth": feature_width,
            "depths": list(DEPTHS),
            "value_width": VALUE_WIDTH,
            "ridge_denominator": ridge_denominator,
            "ridge_clamp": ridge_clamp,
            "ridge_multiplier": RIDGE,
            "parameter_multiplier": len(self.write_keys[0].branches) + 1,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def state(self, streams, *, finish, writer_cache=None):
        blocks = []
        self.write_addresses = self.bounded_ridge
        try:
            for stream in streams:
                if writer_cache is None:
                    blocks.append(self.writer_values(stream.ids))
                else:
                    blocks.append(self.cached_writes(stream.ids, writer_cache))
        finally:
            self.write_addresses = False
        return merge_writes(streams, blocks)

    def stream_solves(self, states):
        if not self.bounded_ridge:
            return False
        width = 2 * self.omega.shape[-1]
        writes = [len(state.ticks) for state in states]
        return any(n >= width for n in writes) or 8 * sum(n * n for n in writes) > SOLVE_BYTES

    def prefix_read(self, state, ticks, omega, *, shared=None):
        ends, rows = prefix_ends(state, ticks)
        ridge = ridge_policy(KEYS, 2 * self.omega.shape[-1], self.pheromone_ridge)
        return PrefixRead(state, tuple(ends[i] for i in rows), omega, ridge, shared=shared,
                          hoist_dual=self.hoist_dual_prefixes)

    def to_device(self, tensor):
        if self.spd_solve and tensor.device.type == "cpu" and self.omega.device.type == "cuda":
            return tensor.pin_memory().to(self.omega.device, non_blocking=True)
        return super().to_device(tensor)

    def compile_host_norms(self):
        """Compile every Gemma RMSNorm and the read-gate math with dynamic shapes; Dynamo's recompile limit is
        raised to COMPILE_RECOMPILE_LIMIT, and `compiled_graphs()` counts what it compiled."""
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, COMPILE_RECOMPILE_LIMIT)
        norm = torch.compile(host_rms_norm, dynamic=True, backend=COMPILE_BACKEND)
        for module in self.host.modules():
            if type(module).__name__ == "Gemma3RMSNorm":
                module.forward = (lambda m: lambda x: norm(x, m.weight, m.eps))(module)
        self.compiled_inject = torch.compile(P4Runner.inject, dynamic=True, backend=COMPILE_BACKEND)
        self.compile_norms = True

    def inject(self, hidden, name, value, bound):
        if self.compiled_inject is not None:
            return self.compiled_inject(self, hidden, name, value, bound)
        return super().inject(hidden, name, value, bound)

    def read(self, hidden, name, depth):
        project = self.write_keys[0] if name == "0" else self.read_keys[name]
        delivery, cue = self.delivery, self.query_cue

        def read_board(hidden):
            key = self.features(hidden, depth, project, cue)
            return delivery.board.read(depth, key, delivery.indices)

        if isinstance(delivery, HybridDelivery):
            value, bound = delivery.read(depth, self.features(hidden, depth, project, cue))
        elif isinstance(delivery.board, SolvedBoard):
            def query_features(hidden):
                return P4Runner.features(self, hidden, depth, project, cue)

            value, bound = delivery.board.read_rows(depth, hidden, query_features)
        elif torch.is_grad_enabled():
            value, bound = checkpoint(read_board, hidden, use_reentrant=False, preserve_rng_state=False)
        else:
            value, bound = read_board(hidden)
        return self.inject(hidden, name, value, bound)

    def logits(self, ids, ticks, state=None):
        tokens = self.omega.new_tensor(ids, dtype=torch.long)[None]
        if state is None:
            self.delivery = None
        elif self.stream_solves([state]):
            self.delivery = HybridDelivery((self.prefix_read(state, ticks, self.omega),))
        else:
            self.delivery = joined([prefix_tables(
                state, ticks, truncated=self.truncated_board, pheromone_ridge=self.pheromone_ridge,
                omega=self.omega if self.bounded_ridge else None)], len(ticks))
        try:
            return self.query_forward(self.host, tokens, use_cache=False).logits[0].float()
        finally:
            self.delivery = None

    def batch_loss(self, examples, *, output_limit):
        streams = [stream for group, _ in examples for stream in group]
        # Training on the truncated board keeps each write's KEYS-wide address, not its 25600-wide features.
        addressed = self.truncated_board and (torch.is_grad_enabled() or self.bounded_ridge)
        self.write_addresses = addressed
        try:
            if self.bounded_ridge and len(streams) > 32:
                blocks = []
                for start in range(0, len(streams), 32):
                    blocks.append(self.batch_writer_values(streams[start:start + 32]))
                width = max(block[0].shape[1] for block in blocks)
                key, gate, value = (torch.cat([F.pad(t, (0, 0, 0, 0, 0, width - t.shape[1])) for t in parts])
                                    for parts in zip(*blocks, strict=True))
            else:
                key, gate, value = self.batch_writer_values(streams)
        finally:
            self.write_addresses = False
        return self.loss_from_writes(examples, streams, key, gate, value, output_limit=output_limit,
                                     omega=self.omega if addressed else None)

    def loss_from_writes(self, examples, streams, key, gate, value, *, output_limit, omega=None):
        blocks = {id(stream): (key[i, :stream.write_count].transpose(0, 1),
                               gate[i, :stream.write_count].squeeze(-1).transpose(0, 1),
                               value[i, :stream.write_count].transpose(0, 1))
                  for i, stream in enumerate(streams)}
        requests, targets, positions, states, clocks = [], [], [], [], []
        for group, jobs in examples:
            finish = self.finish(group)
            for job in jobs:
                stream = group[job.requester]
                target = (*self.tokenizer.encode(job.answer, add_special_tokens=False), self.tokenizer.eos_token_id)
                if len(target) > output_limit:
                    raise ValueError("answer exceeds the registered output limit")
                peers = tuple(peer for i, peer in enumerate(group) if i != job.requester)
                state = merge_writes(peers, [blocks[id(peer)] for peer in peers], spd=self.spd_solve)
                ticks = (*stream.ticks[:-1], *((finish,) * len(target)))
                states.append(state)
                clocks.append(ticks)
                requests.append(torch.tensor((*stream.ids, *target[:-1])))
                targets.append(torch.tensor(target))
                positions.append(torch.arange(len(stream.ids) - 1, len(stream.ids) - 1 + len(target)))
        if self.stream_solves(states):
            losses = []
            for start in range(0, len(requests), 4):
                part = slice(start, start + 4)
                width = max(map(len, requests[part]))
                delivery = HybridDelivery(tuple(self.prefix_read(state, ticks, omega).sized(width)
                                                for state, ticks in zip(states[part], clocks[part], strict=True)))
                loss = self.batch_answer_loss(requests[part], targets[part], positions[part], delivery)
                losses.append(len(requests[part]) * loss)
            return sum(losses) / len(requests)
        deliveries = [(state, *prefix_ends(state, ticks)) if omega is not None and self.solve_on_read
                      else prefix_tables(state, ticks, truncated=self.truncated_board, omega=omega,
                                         spd=self.spd_solve, fused=self.fused_board,
                                         pheromone_ridge=self.pheromone_ridge)
                      for state, ticks in zip(states, clocks, strict=True)]
        width = max(map(len, requests))
        delivery = (solved_delivery(deliveries, width, omega, self.spd_solve, self.fused_board, self.gram_reuse,
                                    keep_intermediates=self.keep_intermediates, pheromone_ridge=self.pheromone_ridge)
                    if omega is not None and self.solve_on_read else joined(deliveries, width, spd=self.spd_solve))
        return self.batch_answer_loss(requests, targets, positions, delivery)

    def decode_cached_batch(self, requests, *, output_limit, prefill_size=None):
        if self.bounded_ridge and self.reuse_decode_tables and self.shared_prefill_tables is None:
            with self.reuse_write_tables([requests]):
                return super().decode_cached_batch(requests, output_limit=output_limit, prefill_size=prefill_size)
        return super().decode_cached_batch(requests, output_limit=output_limit, prefill_size=prefill_size)

    def decode_tables(self, requests):
        # --wide-eval-decode copies each stop list from pinned memory, so no request blocks the host on a pageable
        # copy; the values, and so the tables, are the same.
        pinned = self.wide_eval_prefill is not None
        if self.bounded_ridge:
            return [self.prefix_read(state, (*stream.ticks[:-1], finish), self.omega,
                                     shared=self.shared_prefill_tables)
                    for stream, finish, state in requests if state is not None]
        tables = [prefix_tables(state, (*stream.ticks[:-1], finish), truncated=self.truncated_board, pinned=pinned,
                                pheromone_ridge=self.pheromone_ridge)
                  for stream, finish, state in requests if state is not None]
        if pinned:
            self.count_decode(tables=len(tables))
        return tables

    def cached_deliveries(self, tables, width):
        if isinstance(tables[0], PrefixRead):
            return (HybridDelivery(tuple(row.sized(width, left=True) for row in tables)),
                    HybridDelivery(tuple(row.last() for row in tables)))
        full = joined(tables, width, left=True, spd=self.wide_eval_prefill is not None)
        # Token steps read only each request's last prefix; keep just those rows so the prefix tables can go.
        last = full.indices[:, -1]
        return full, Delivery(full.board[last], torch.arange(len(last), device=last.device)[:, None])

    def merge_deliveries(self, deliveries):
        if len(deliveries) == 1:
            return deliveries[0]
        if isinstance(deliveries[0], HybridDelivery):
            return HybridDelivery(tuple(row for delivery in deliveries for row in delivery.rows))
        board = DualBoard.join([delivery.board for delivery in deliveries])
        return Delivery(board, torch.arange(1, len(board), device=board.rows.device)[:, None])

    def recompute_delivery(self, tables, active, length):
        if isinstance(tables[0], PrefixRead):
            return HybridDelivery(tuple(tables[i].sized(length) for i in active))
        return joined([tables[i] for i in active], length)
