"""BASED 2nd-order Taylor primal ridge P4 runner (fixed O(1) primal board, exact primal-dual equivalence)."""

import math
from bisect import bisect_left
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from shared_board.keep_intermediates import projection_contexts
from shared_board.p4_realistic_capacity import (
    CapacityP4Runner,
    Delivery,
    ReadChunk,
    T4_PORT_CAPACITY,
    host_tensor,
    leading_solve,
    merge_writes,
    prefix_ends,
    recompute,
    solve_chunks,
)
from shared_board.p4_realistic_runner import DEPTHS, VALUE_WIDTH
from shared_board.ridge_primitives import KEYS, RIDGE, SOLVE_BYTES, DualBoard, safe_sqrt
from torch.utils.checkpoint import checkpoint

TAYLOR_GROUPS = 16
TAYLOR_HEAD_DIM = KEYS // TAYLOR_GROUPS  # 16 (BASED Sec. 4.1 recommended d' = 16)
TAYLOR_TAU = float(math.sqrt(TAYLOR_HEAD_DIM))  # 4.0 (matches q/d'^{1/4} on unit-RMS vectors)
TAYLOR_FEATURE_WIDTH = 1 + TAYLOR_GROUPS * (TAYLOR_HEAD_DIM + TAYLOR_HEAD_DIM * (TAYLOR_HEAD_DIM + 1) // 2)  # 2433

_TRIU_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _triu_indices(dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (dim, device)
    cached = _TRIU_CACHE.get(key)
    if cached is None:
        cached = tuple(torch.triu_indices(dim, dim, offset=1, device=device))
        _TRIU_CACHE[key] = cached
    return cached


def taylor_norm_const(tau: float = TAYLOR_TAU) -> float:
    return 1.0 + tau + 0.5 * tau * tau


def taylor_normalize(address: torch.Tensor, *, groups: int = TAYLOR_GROUPS, tau: float = TAYLOR_TAU) -> torch.Tensor:
    """Split (..., KEYS) address into `groups` heads and L2-normalize each head to radius sqrt(tau)."""
    head_dim = address.shape[-1] // groups
    if head_dim * groups != address.shape[-1]:
        raise ValueError(f"address width {address.shape[-1]} is not divisible by groups={groups}")
    u = address.reshape(*address.shape[:-1], groups, head_dim)
    return F.normalize(u, dim=-1, eps=1e-6) * math.sqrt(tau)


def taylor_features(address: torch.Tensor, *, groups: int = TAYLOR_GROUPS, tau: float = TAYLOR_TAU) -> torch.Tensor:
    """Deterministic unit-norm 2nd-order Block-Taylor feature map phi: R^256 -> R^2433.

    For two addresses q, k:
        phi(q)^T phi(k) = (1 + (1/G) sum_g [u_g(q)^T u_g(k) + 0.5 (u_g(q)^T u_g(k))^2]) / (1 + tau + 0.5 tau^2),
    with ||phi(a)||_2 = 1 for every nonzero address a.
    """
    u = taylor_normalize(address, groups=groups, tau=tau)
    head_dim = u.shape[-1]
    idx_i, idx_j = _triu_indices(head_dim, u.device)
    diag = (u * u) / math.sqrt(2.0)
    off = u[..., idx_i] * u[..., idx_j]
    per_group = torch.cat((u, diag, off), dim=-1).reshape(*address.shape[:-1], -1) / math.sqrt(groups)
    one = torch.ones((*address.shape[:-1], 1), dtype=address.dtype, device=address.device)
    return torch.cat((one, per_group), dim=-1) / math.sqrt(taylor_norm_const(tau))


def taylor_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
) -> torch.Tensor:
    """Exact FP64 inner product phi(query_addr) @ phi(key_addr)^T without materializing the 2433-d vectors.

    Shapes: query_addr (..., Q, KEYS), key_addr (..., K, KEYS) -> (..., Q, K) in float64.
    """
    uq = taylor_normalize(query_addr.double(), groups=groups, tau=tau).transpose(-3, -2)
    uk = taylor_normalize(key_addr.double(), groups=groups, tau=tau).transpose(-3, -2)
    dots = uq @ uk.mT  # (..., G, Q, K)
    poly = 1.0 + dots + 0.5 * dots.square()
    return poly.mean(dim=-3) / taylor_norm_const(tau)


def taylor_gram_and_kernel(
    query_addr: torch.Tensor,
    key_addr: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    need_gram: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Compute both key-key Gram and query-key kernel in one normalized-head pass."""
    norm_c = taylor_norm_const(tau)
    uq = taylor_normalize(query_addr.double(), groups=groups, tau=tau).transpose(-3, -2)
    uk = taylor_normalize(key_addr.double(), groups=groups, tau=tau).transpose(-3, -2)
    qdots = uq @ uk.mT
    kernel = (1.0 + qdots + 0.5 * qdots.square()).mean(dim=-3) / norm_c
    if not need_gram:
        return None, kernel
    kdots = uk @ uk.mT
    gram = (1.0 + kdots + 0.5 * kdots.square()).mean(dim=-3) / norm_c
    return gram, kernel


def taylor_primal_moments(
    addresses: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    *,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order-free additive O(1) primal board accumulation: G = sum_i g_i phi_i phi_i^T, H = sum_i g_i phi_i v_i^T.

    Input shapes: addresses (W, KEYS), gates (W,), values (W, V).
    Output shapes: gram (D, D) float64, moment (D, V) float64 where D = TAYLOR_FEATURE_WIDTH.
    """
    head_dim = addresses.shape[-1] // groups
    width = 1 + groups * (head_dim + head_dim * (head_dim + 1) // 2)
    gram = addresses.new_zeros((width, width), dtype=torch.float64)
    moment = addresses.new_zeros((width, values.shape[-1]), dtype=torch.float64)
    total = addresses.shape[0]
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        phi = taylor_features(addresses[start:stop].double(), groups=groups, tau=tau)
        weighted = phi.mT * gates[start:stop].double()
        gram = gram + weighted @ phi
        moment = moment + weighted @ values[start:stop].double()
    return gram, moment


def taylor_primal_solve(
    gram: torch.Tensor,
    moment: torch.Tensor,
    *,
    ridge_width: int = KEYS,
    ridge_floor: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve (G + lambda I) W = H in FP64 via Cholesky and return (W, ||W||_F)."""
    diag_sum = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    ridge = RIDGE * (diag_sum / ridge_width).clamp_min(ridge_floor)
    system = gram.clone()
    system.diagonal(dim1=-2, dim2=-1).add_(ridge[..., None])
    factor, _ = torch.linalg.cholesky_ex(system, check_errors=False)
    half = torch.linalg.solve_triangular(factor, moment, upper=False)
    table = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    norm = safe_sqrt(table.square().sum((-2, -1)))
    return table, norm


@dataclass(frozen=True)
class TaylorAddressBoard(DualBoard):
    """`DualBoard` whose `features` holds (..., KEYS) addresses; reads evaluate exact Block-Taylor kernels."""

    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU

    @classmethod
    def of(cls, board: DualBoard, groups: int = TAYLOR_GROUPS, tau: float = TAYLOR_TAU):
        return cls(board.features, board.rows, board.coef, board.norm, groups, tau)

    def __getitem__(self, index):
        if isinstance(index, int) or (torch.is_tensor(index) and index.dim() == 0):
            row = self.rows[index]
            written = taylor_features(self.features[row].double(), groups=self.groups, tau=self.tau)
            return written.mT @ self.coef[index]
        return TaylorAddressBoard.of(DualBoard.__getitem__(self, index), self.groups, self.tau)

    @torch.no_grad()
    def table(self, index):
        return self[index]

    def read(self, depth: int, query_addr: torch.Tensor, indices: torch.Tensor):
        address = self.features[self.rows[indices[:, -1]], depth]  # (B, W, KEYS)
        kernel = taylor_kernel(query_addr, address, groups=self.groups, tau=self.tau)  # (B, T, W)
        read = (kernel[..., None, :] @ self.coef[indices, depth]).squeeze(-2)
        return read.to(query_addr.dtype), self.norm[indices, depth][..., None].to(query_addr.dtype)


@dataclass(frozen=True)
class TaylorPrimalPrefix:
    """Explicit O(1) primal board reads for one request (used when writes >= D or force_primal=True)."""

    writes: object
    ends: tuple[int, ...]
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    ridge_width: int = KEYS
    ridge_floor: float = 1e-12
    cache: dict = field(default_factory=dict, compare=False)

    def read(self, depth: int, query_addr: torch.Tensor):
        writes = self.writes
        addr = writes.features[depth]
        gates = writes.gates[depth]
        values = writes.values[depth]
        head_dim = addr.shape[-1] // self.groups
        width = 1 + self.groups * (head_dim + head_dim * (head_dim + 1) // 2)
        gram = addr.new_zeros((width, width), dtype=torch.float64)
        moment = addr.new_zeros((width, values.shape[-1]), dtype=torch.float64)
        final_cache = self.cache.setdefault(depth, {})
        prev_end = 0
        out_vals, out_norms = [], []
        # Group consecutive identical prefix ends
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
            else:
                cached = final_cache.get(end) if end == self.ends[-1] else None
                if cached is None:
                    if end > prev_end:
                        dg, dm = taylor_primal_moments(
                            addr[prev_end:end], gates[prev_end:end], values[prev_end:end],
                            groups=self.groups, tau=self.tau,
                        )
                        gram = gram + dg
                        moment = moment + dm
                        prev_end = end
                    table, norm = taylor_primal_solve(
                        gram, moment, ridge_width=self.ridge_width, ridge_floor=self.ridge_floor
                    )
                    if end == self.ends[-1]:
                        final_cache[end] = (table, norm)
                else:
                    table, norm = cached
                q_phi = taylor_features(query_addr[idx:stop].double(), groups=self.groups, tau=self.tau)
                out_vals.append((q_phi @ table).to(query_addr.dtype))
                out_norms.append(norm.to(query_addr.dtype).expand(count, 1))
            idx = stop
        return torch.cat(out_vals, dim=0), torch.cat(out_norms, dim=0)

    def sized(self, width: int, *, left: bool = False):
        if left:
            ends = (0,) * (width - len(self.ends)) + self.ends
        else:
            ends = self.ends + (self.ends[-1],) * (width - len(self.ends))
        return TaylorPrimalPrefix(self.writes, ends, self.groups, self.tau, self.ridge_width, self.ridge_floor, self.cache)

    def last(self):
        return TaylorPrimalPrefix(self.writes, self.ends[-1:], self.groups, self.tau, self.ridge_width, self.ridge_floor, self.cache)


@dataclass(frozen=True)
class TaylorPrimalDelivery:
    rows: tuple[TaylorPrimalPrefix, ...]

    def read(self, depth: int, query_addr: torch.Tensor):
        return tuple(
            torch.stack(parts)
            for parts in zip(*(row.read(depth, q) for row, q in zip(self.rows, query_addr, strict=True)), strict=True)
        )


def taylor_truncated_dual_solve(
    addresses: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    ends: torch.Tensor,
    *,
    stops=None,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    spd: bool = False,
    fused=False,
):
    """Exact dual solve using the Block-Taylor kernel; matches primal solve to FP64 precision."""
    count = addresses.shape[-2]
    if not count:
        shape = (len(ends), *gates.shape[:-1])
        return (
            values.new_zeros((*shape, 0, values.shape[-1]), dtype=torch.float64),
            values.new_zeros(shape, dtype=torch.float64),
        )
    gates, values = gates.double(), values.double()
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (addresses, gates, values))
    gram_fn = lambda a: taylor_kernel(a, a, groups=groups, tau=tau)
    kernel = checkpoint(gram_fn, addresses, use_reentrant=False, preserve_rng_state=False) if grad else gram_fn(addresses)
    stops = ends.tolist() if stops is None else stops
    feature_width = 1 + groups * ((addresses.shape[-1] // groups) + (addresses.shape[-1] // groups) * ((addresses.shape[-1] // groups) + 1) // 2)
    # Dummy omega-like sentinel isn't needed: pass feature_width via a tiny zero-cost check by calling leading_solve
    # with addresses padded? No: leading_solve only uses `features.shape[-1]` to check `feature_width >= count`!
    coefficients, norms = [], []
    for start, stop, width in solve_chunks(stops, len(DEPTHS)):
        # When count <= feature_width (always true for dual), leading_solve uses LeadingCholesky/LeadingSolve directly
        # if we pass a placeholder feature tensor whose last dim >= width or use a tiny view.
        if width <= feature_width and fused == "function" and spd:
            from shared_board.p4_realistic_capacity import LeadingCholesky
            fn = lambda k, g, v, e, w=width: LeadingCholesky.apply(k, g, v, e, w, KEYS, 1e-12)
        elif width <= feature_width and fused == "function":
            from shared_board.p4_realistic_capacity import LeadingSolve
            fn = lambda k, g, v, e, w=width: LeadingSolve.apply(k, g, v, e, w, KEYS, 1e-12)
        else:
            def fn(k, g, v, e, w=width):
                # Use explicit feature_width-safe leading_solve path
                dummy = addresses.new_empty((*addresses.shape[:-1], feature_width))
                return leading_solve(k, g, v, e, dummy, w, None, spd, fused, False, False)
        coef, norm = (
            checkpoint(fn, kernel, gates, values, ends[start:stop], use_reentrant=False, preserve_rng_state=False)
            if grad
            else fn(kernel, gates, values, ends[start:stop])
        )
        coefficients.append(F.pad(coef, (0, 0, 0, count - width)))
        norms.append(norm)
    return torch.cat(coefficients), torch.cat(norms)


def taylor_prefix_tables(writes, ticks, *, groups=TAYLOR_GROUPS, tau=TAYLOR_TAU, spd=False, fused=False, pinned=False):
    stops, indices = prefix_ends(writes, ticks)
    ends = (
        host_tensor(stops, writes.features.device)
        if spd or pinned
        else writes.features.new_tensor(stops, dtype=torch.long)
    )
    coef, norm = taylor_truncated_dual_solve(
        writes.features, writes.gates, writes.values, ends,
        stops=stops, groups=groups, tau=tau, spd=spd, fused=fused,
    )
    return TaylorAddressBoard(writes.features[None], ends.new_zeros(len(ends)), coef, norm, groups, tau), indices


def taylor_joined(deliveries, width: int, *, left: bool = False, spd: bool = False, groups=TAYLOR_GROUPS, tau=TAYLOR_TAU):
    boards, rows, offset = [], [], 1
    for board, indices in deliveries:
        boards.append(board)
        row = [i + offset for i in indices]
        padding = width - len(row)
        rows.append(([0] * padding + row) if left else (row + [row[-1]] * padding))
        offset += len(board)
    board = TaylorAddressBoard.of(DualBoard.join(boards), groups, tau)
    device = boards[0].rows.device
    return Delivery(board, host_tensor(rows, device) if spd else torch.tensor(rows, device=device))


@dataclass(frozen=True)
class TaylorSolvedBoard:
    """Drop-in replacement for `SolvedBoard` using exact Block-Taylor kernels + LeadingCholesky."""

    writes: tuple
    chunks: tuple
    order: torch.Tensor
    retain_solves: bool
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    fused: object = False
    final_tables: list = field(default_factory=list)
    spd: bool = False
    gram_reuse: bool = False
    keep_intermediates: bool = False

    def read_rows(self, depth: int, hidden: torch.Tensor, query_address_fn):
        width = max(w.features.shape[-2] for w in self.writes)
        if not width:
            return (
                hidden.new_zeros((*hidden.shape[:-1], VALUE_WIDTH), dtype=torch.float32),
                hidden.new_zeros((*hidden.shape[:-1], 1), dtype=torch.float32),
            )
        addresses = torch.stack([
            F.pad(w.features[depth], (0, 0, 0, width - w.features.shape[-2])) for w in self.writes
        ])
        final = depth == len(DEPTHS) - 1
        reuse = final and bool(self.final_tables)

        def products(source, hidden_in):
            q_addr = query_address_fn(hidden_in)
            gram, kernel = taylor_gram_and_kernel(
                q_addr, source, groups=self.groups, tau=self.tau, need_gram=not reuse
            )
            return gram, kernel.flatten(0, 1)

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
            ]).double()
            values = torch.stack([
                F.pad(w.values[depth], (0, 0, 0, width - w.values.shape[-2])) for w in self.writes
            ]).double()

        feature_width = 1 + self.groups * (
            (addresses.shape[-1] // self.groups)
            + (addresses.shape[-1] // self.groups) * ((addresses.shape[-1] // self.groups) + 1) // 2
        )
        reads = []
        for i, chunk in enumerate(self.chunks):
            if reuse:
                reads.append(recompute(chunk.read, kernel, *self.final_tables[i]))
                continue

            def run_solve(g_mat, gt, val, ends=chunk.ends, count=chunk.width):
                if count <= feature_width and self.fused == "function" and self.spd:
                    from shared_board.p4_realistic_capacity import LeadingCholesky
                    return LeadingCholesky.apply(g_mat, gt, val, ends, count, KEYS, 1e-12)
                if count <= feature_width and self.fused == "function":
                    from shared_board.p4_realistic_capacity import LeadingSolve
                    return LeadingSolve.apply(g_mat, gt, val, ends, count, KEYS, 1e-12)
                dummy = addresses.new_empty((*addresses.shape[:-1], feature_width))
                return leading_solve(g_mat, gt, val, ends, dummy, count, None, self.spd, self.fused, self.gram_reuse, False)

            if final or self.retain_solves:
                tables = run_solve(gram, gates, values) if self.retain_solves else recompute(run_solve, gram, gates, values)
                if final:
                    self.final_tables.append(tables)
                reads.append(recompute(chunk.read, kernel, *tables))
            else:
                def solve_read(kern, g_mat, gt, val, ch=chunk, rs=run_solve):
                    return ch.read(kern, *rs(g_mat, gt, val))

                reads.append(recompute(solve_read, kernel, gram, gates, values))

        return tuple(
            torch.cat(parts)[self.order].reshape(*hidden.shape[:-1], -1)
            for parts in zip(*reads, strict=True)
        )


def taylor_solved_delivery(
    jobs,
    width: int,
    device: torch.device,
    *,
    groups: int = TAYLOR_GROUPS,
    tau: float = TAYLOR_TAU,
    spd: bool = False,
    fused=False,
    gram_reuse: bool = False,
    keep_intermediates: bool = False,
):
    writes, ends, indices = zip(*jobs, strict=True)
    prefix_count = max(map(len, ends))
    schedule = tuple(zip(*(e + [e[-1]] * (prefix_count - len(e)) for e in ends), strict=True))
    stops = [max(e) for e in schedule]
    matrix, rhs = 0, 0
    order = [0] * (len(writes) * width)
    chunks, placed = [], 0
    tensor = (
        (lambda values: host_tensor(values, device))
        if spd
        else (lambda values: torch.tensor(values, dtype=torch.long, device=device))
    )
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
        chunks.append(ReadChunk(count, tensor(schedule[start:stop]), tensor(tokens), tensor(rows), tensor(local), bool(fused)))
    retain_solves = len(DEPTHS) * (6 * matrix + 8 * rhs) <= SOLVE_BYTES
    return Delivery(
        TaylorSolvedBoard(
            writes, tuple(chunks), tensor(order), retain_solves,
            groups=groups, tau=tau, spd=spd, fused=fused,
            gram_reuse=gram_reuse, keep_intermediates=keep_intermediates,
        ),
        None,
    )


class TaylorPrimalP4Runner(CapacityP4Runner):
    """P4 runner using BASED 2nd-order Block-Taylor features (D=2433) with exact O(1) primal ridge state.

    - Exact same 4,935,196 trainable interface parameters as native CapacityP4Runner.
    - Deterministic analytic kernel (no random omega projection).
    - Automatically uses exact dual LeadingCholesky when writes < D (fast 4-agent training/eval) and
      switches to exact O(1) incremental primal Cholesky when writes >= D or `force_primal=True` (100-agent scaling).
    """

    def __init__(
        self,
        host,
        tokenizer,
        *,
        read_floor,
        write_gate_start,
        groups: int = TAYLOR_GROUPS,
        tau: float = TAYLOR_TAU,
        vsa_ngram_keys: bool = False,
        force_primal: bool = False,
    ):
        self.taylor_groups = groups
        self.taylor_tau = float(tau)
        self.force_primal = force_primal
        super().__init__(
            host,
            tokenizer,
            read_floor=read_floor,
            write_gate_start=write_gate_start,
            port_capacity=T4_PORT_CAPACITY,
            pheromone_ridge=False,
            vsa_ngram_keys=vsa_ngram_keys,
        )
        # Drop the unused 20x random Fourier omega to save device memory; keep a tiny 1-element device anchor.
        self.register_buffer("omega", torch.empty((1,), dtype=torch.float32), persistent=False)

    @property
    def taylor_feature_width(self) -> int:
        head_dim = KEYS // self.taylor_groups
        return 1 + self.taylor_groups * (head_dim + head_dim * (head_dim + 1) // 2)

    def geometry(self):
        # Called during CapacityP4Runner.__init__ before self.omega is replaced; handle both cleanly.
        if not hasattr(self, "taylor_groups"):
            return super().geometry()
        if hasattr(self, "omega") and self.omega.ndim == 3:
            # During super().__init__ validation
            return super().geometry()
        d = self.taylor_feature_width
        return {
            "feature_map": "block_taylor_2nd_order",
            "taylor_groups": self.taylor_groups,
            "taylor_head_dim": KEYS // self.taylor_groups,
            "taylor_tau": self.taylor_tau,
            "key_coordinates_per_depth": d,
            "primal_state_bytes_per_depth_fp64": d * (d + VALUE_WIDTH) * 8,
            "depths": list(DEPTHS),
            "value_width": VALUE_WIDTH,
            "ridge_denominator": KEYS,
            "ridge_clamp": 1e-12,
            "ridge_multiplier": RIDGE,
            "parameter_multiplier": len(self.write_keys[0].branches) + 1,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def features(self, raw, depth, project, cue=None):
        addr = self.address(raw, project, cue)
        if self.write_addresses:
            return addr
        return taylor_features(addr, groups=self.taylor_groups, tau=self.taylor_tau)

    def _use_primal(self, state) -> bool:
        return self.force_primal or len(state.ticks) >= self.taylor_feature_width

    def _primal_prefix(self, state, ticks):
        ends, rows = prefix_ends(state, ticks)
        return TaylorPrimalPrefix(
            state, tuple(ends[i] for i in rows),
            groups=self.taylor_groups, tau=self.taylor_tau,
            ridge_width=KEYS, ridge_floor=1e-12,
        )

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
        return merge_writes(streams, blocks, spd=self.spd_solve)

    def read(self, hidden, name, depth):
        project = self.write_keys[0] if name == "0" else self.read_keys[name]
        delivery, cue = self.delivery, self.query_cue
        if isinstance(delivery, TaylorPrimalDelivery):
            q_addr = self.address(hidden, project, cue)
            value, bound = delivery.read(depth, q_addr)
        elif isinstance(delivery.board, TaylorSolvedBoard):
            value, bound = delivery.board.read_rows(depth, hidden, lambda h: self.address(h, project, cue))
        elif isinstance(delivery.board, TaylorAddressBoard):
            def read_board(h):
                return delivery.board.read(depth, self.address(h, project, cue), delivery.indices)
            value, bound = (
                checkpoint(read_board, hidden, use_reentrant=False, preserve_rng_state=False)
                if torch.is_grad_enabled()
                else read_board(hidden)
            )
        else:
            return super().read(hidden, name, depth)
        return self.inject(hidden, name, value, bound)

    def logits(self, ids, ticks, state=None):
        tokens = self.omega.new_tensor(ids, dtype=torch.long)[None]
        if state is None:
            self.delivery = None
        elif self._use_primal(state):
            self.delivery = TaylorPrimalDelivery((self._primal_prefix(state, ticks),))
        else:
            self.delivery = taylor_joined(
                [taylor_prefix_tables(state, ticks, groups=self.taylor_groups, tau=self.taylor_tau, spd=self.spd_solve)],
                len(ticks),
                groups=self.taylor_groups,
                tau=self.taylor_tau,
            )
        try:
            return self.query_forward(self.host, tokens, use_cache=False).logits[0].float()
        finally:
            self.delivery = None

    def batch_loss(self, examples, *, output_limit):
        streams = [stream for group, _ in examples for stream in group]
        self.write_addresses = True
        try:
            key, gate, value = self.batch_writer_values(streams)
        finally:
            self.write_addresses = False
        return self._taylor_loss_from_writes(examples, streams, key, gate, value, output_limit=output_limit)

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

        width = max(map(len, requests))
        if self.solve_on_read and not any(self._use_primal(s) for s in states):
            deliveries = [(state, *prefix_ends(state, ticks)) for state, ticks in zip(states, clocks, strict=True)]
            delivery = taylor_solved_delivery(
                deliveries, width, self.omega.device,
                groups=self.taylor_groups, tau=self.taylor_tau,
                spd=self.spd_solve, fused=self.fused_board,
                gram_reuse=self.gram_reuse, keep_intermediates=self.keep_intermediates,
            )
        elif any(self._use_primal(s) for s in states):
            delivery = TaylorPrimalDelivery(tuple(
                self._primal_prefix(state, ticks).sized(width)
                for state, ticks in zip(states, clocks, strict=True)
            ))
        else:
            deliveries = [
                taylor_prefix_tables(
                    state, ticks, groups=self.taylor_groups, tau=self.taylor_tau,
                    spd=self.spd_solve, fused=self.fused_board,
                )
                for state, ticks in zip(states, clocks, strict=True)
            ]
            delivery = taylor_joined(
                deliveries, width, spd=self.spd_solve, groups=self.taylor_groups, tau=self.taylor_tau
            )
        return self.batch_answer_loss(requests, targets, positions, delivery)

    def decode_tables(self, requests):
        pinned = self.wide_eval_prefill is not None
        active = [(stream, finish, state) for stream, finish, state in requests if state is not None]
        if any(self._use_primal(state) for _, _, state in active):
            return [self._primal_prefix(state, (*stream.ticks[:-1], finish)) for stream, finish, state in active]
        tables = [
            taylor_prefix_tables(
                state, (*stream.ticks[:-1], finish),
                groups=self.taylor_groups, tau=self.taylor_tau,
                spd=self.spd_solve, pinned=pinned,
            )
            for stream, finish, state in active
        ]
        if pinned:
            self.count_decode(tables=len(tables))
        return tables

    def cached_deliveries(self, tables, width):
        if isinstance(tables[0], TaylorPrimalPrefix):
            return (
                TaylorPrimalDelivery(tuple(row.sized(width, left=True) for row in tables)),
                TaylorPrimalDelivery(tuple(row.last() for row in tables)),
            )
        full = taylor_joined(
            tables, width, left=True, spd=self.wide_eval_prefill is not None,
            groups=self.taylor_groups, tau=self.taylor_tau,
        )
        last = full.indices[:, -1]
        return full, Delivery(full.board[last], torch.arange(len(last), device=last.device)[:, None])

    def merge_deliveries(self, deliveries):
        if len(deliveries) == 1:
            return deliveries[0]
        if isinstance(deliveries[0], TaylorPrimalDelivery):
            return TaylorPrimalDelivery(tuple(row for d in deliveries for row in d.rows))
        board = TaylorAddressBoard.of(
            DualBoard.join([d.board for d in deliveries]), self.taylor_groups, self.taylor_tau
        )
        return Delivery(board, torch.arange(1, len(board), device=board.rows.device)[:, None])

    def recompute_delivery(self, tables, active, length):
        if isinstance(tables[0], TaylorPrimalPrefix):
            return TaylorPrimalDelivery(tuple(tables[i].sized(length) for i in active))
        return taylor_joined(
            [tables[i] for i in active], length, groups=self.taylor_groups, tau=self.taylor_tau
        )
