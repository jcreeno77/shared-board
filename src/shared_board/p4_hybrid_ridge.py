"""Stream exact causal ridge reads without storing a solve per prefix."""

from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import sqrt

import torch
from torch.utils.checkpoint import checkpoint
from shared_board.p4_decode_timing import decode_span
from shared_board.ridge_primitives import RIDGE

WRITE_CHUNK = 128
PREFILL_TABLE_BYTES = 1536 << 20
MAX_SOLVE_GRAPHS = 32
_solve_graphs = ContextVar("prefix_solve_graphs", default=None)


class PrefixSolveGraphError(RuntimeError):
    pass


def _eager_solve(system, rhs):
    return torch.linalg.solve_ex(system, rhs, check_errors=False)


def _tensor_bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def _solve_layout(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.device


class _SolveGraph:
    def __init__(self, system, rhs, stream, capture_stream):
        self.inputs = tuple(torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
                            for t in (system, rhs))
        capture_stream.wait_stream(stream)
        with torch.cuda.device(system.device), torch.cuda.stream(capture_stream):
            for _ in range(3):
                _eager_solve(*self.inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=capture_stream):
                self.result, self.info = _eager_solve(*self.inputs)
        stream.wait_stream(capture_stream)

    def run(self, system, rhs):
        for static, live in zip(self.inputs, (system, rhs), strict=True):
            static.copy_(live)
        self.graph.replay()
        return self.result.clone(), self.info


class PrefixSolveGraphs:
    def __init__(self):
        self.graphs = {}
        self.seen = set()
        self.capture_stream = None
        self.stream = None
        self.replays = self.fallbacks = self.verified = 0
        self.verify = False

    @contextmanager
    def use(self, *, verify=False):
        self.verify = verify
        token = _solve_graphs.set(self)
        try:
            yield
        finally:
            _solve_graphs.reset(token)
            self.verify = False

    def _lookup(self, system, rhs):
        if (torch.is_grad_enabled() or not system.is_cuda or rhs.device != system.device
                or any(t.ndim != 2 or t.dtype != torch.float64 or not t.is_contiguous() or not t.numel()
                       or t.is_neg() for t in (system, rhs))):
            return None
        stream = torch.cuda.current_stream(system.device)
        if self.stream is not None and self.stream != stream:
            return None
        key = tuple(map(_solve_layout, (system, rhs)))
        entry = self.graphs.get(key)
        if entry is not None or self.verify or len(self.graphs) >= MAX_SOLVE_GRAPHS:
            return entry
        if key not in self.seen:
            self.seen.add(key)
            return None
        if self.capture_stream is None:
            self.stream = stream
            self.capture_stream = torch.cuda.Stream(device=system.device)
        try:
            entry = _SolveGraph(system, rhs, stream, self.capture_stream)
        except RuntimeError as error:
            raise PrefixSolveGraphError(f"Serial FP64 capture failed for {key}: {error}") from error
        self.graphs[key] = entry
        return entry

    def solve(self, system, rhs):
        entry = self._lookup(system, rhs)
        if entry is None:
            result, info = _eager_solve(system, rhs)
            self.fallbacks += 1
        else:
            try:
                result, info = entry.run(system, rhs)
            except RuntimeError as error:
                raise PrefixSolveGraphError(f"Serial FP64 replay failed for {tuple(system.shape)} "
                                            f"with RHS {tuple(rhs.shape)}: {error}") from error
            self.replays += 1
        if self.verify:
            eager, eager_info = _eager_solve(system, rhs)
            if not (torch.equal(_tensor_bytes(result), _tensor_bytes(eager))
                    and torch.equal(_tensor_bytes(info), _tensor_bytes(eager_info))):
                raise PrefixSolveGraphError(f"Serial FP64 solve or info differs for {tuple(system.shape)} "
                                            f"with RHS {tuple(rhs.shape)} at matrix {self.verified + 1}")
            self.verified += 1
        return result


def _prefix_solve(system, rhs):
    graphs = _solve_graphs.get()
    return _eager_solve(system, rhs)[0] if graphs is None else graphs.solve(system, rhs)


def features(raw, omega):
    if omega is None:
        return raw.double()
    angles = raw @ omega
    return (torch.cat((angles.cos(), angles.sin()), -1) / sqrt(omega.shape[-1])).double()


def moments(raw, gates, values, omega):
    x = features(raw, omega)
    weighted = x.mT * gates.double()
    return weighted @ x, weighted @ values.double()


def accumulate(gram, moment, raw, gates, values, start, end, omega, *, rematerialize=False):
    for i in range(start, end, WRITE_CHUNK):
        j = min(i + WRITE_CHUNK, end)
        args = raw[i:j], gates[i:j], values[i:j], omega
        g, m = (checkpoint(moments, *args, use_reentrant=False, preserve_rng_state=False)
                if rematerialize else moments(*args))
        gram, moment = (g, m) if gram is None else (gram + g, moment + m)
    return gram, moment


def table_at(raw, gates, values, end, omega, ridge_width, ridge_floor, gram=None, moment=None, precomputed=None):
    width = raw.shape[-1] if omega is None else 2 * omega.shape[-1]
    if not end:
        return raw.new_zeros((width, values.shape[-1]), dtype=torch.float64)
    if end < width:
        if precomputed is not None:
            x_all, g_all, v_all, kernel_all = precomputed
            x, g, rhs = x_all[:end], g_all[:end], v_all[:end]
            kernel = kernel_all[:end, :end]
        else:
            x, g, rhs = features(raw[:end], omega), gates[:end].double(), values[:end].double()
            kernel = x @ x.mT
        ridge = RIDGE * ((g * kernel.diagonal()).sum() / ridge_width).clamp_min(ridge_floor)
        system = kernel * g
        system.diagonal().add_(ridge)
        weighted = x.mT * g
        with decode_span("ridge_solve"):
            solved = _prefix_solve(system, rhs)
        return weighted @ solved
    if gram is None:
        gram, moment = accumulate(gram, moment, raw, gates, values, 0, end, omega,
                                  rematerialize=torch.is_grad_enabled())
    ridge = RIDGE * (gram.diagonal().sum() / ridge_width).clamp_min(ridge_floor)
    # Factor one prefix at a time. No batched F×F systems or prefix history on device.
    system = gram.clone()
    system.diagonal().add_(ridge)
    with decode_span("ridge_solve"):
        return _prefix_solve(system, moment)


def project(query, table, table_norm=None):
    read = (query.double() @ table).to(query.dtype)
    if table_norm is None:
        table_norm = torch.linalg.vector_norm(table)
    return read, table_norm.to(query.dtype)


def read_prefixes(query, raw, gates, values, ends, omega, ridge_width, ridge_floor, final=None,
                  shared=None, shared_key=None, hoist_dual=False):
    width = raw.shape[-1] if omega is None else 2 * omega.shape[-1]
    output, norm = [], []
    gram = moment = None
    previous = start = 0
    counts = Counter(ends)
    precomputed = None
    if hoist_dual and final is not None and not torch.is_grad_enabled():
        dual_misses = [
            end for end in counts
            if 0 < end < width
            and not (final is not None and end == ends[-1] and end in final)
            and not (shared is not None and (*shared_key, end) in shared.tables)
        ]
        if len(dual_misses) >= 2:
            max_dual = max(dual_misses)
            with decode_span("prefix_table"):
                x_all = features(raw[:max_dual], omega)
                g_all = gates[:max_dual].double()
                v_all = values[:max_dual].double()
                kernel_all = x_all @ x_all.mT
                precomputed = (x_all, g_all, v_all, kernel_all)
    for end, count in counts.items():
        if end == 0 and final is not None:
            read = query.new_zeros((count, values.shape[-1]))
            read.masked_fill_(~query[start:start + count].isfinite().all(dim=-1, keepdim=True), float("nan"))
            output.append(read)
            norm.append(query.new_zeros((count, 1)))
            start += count
            continue
        keep_final = final is not None and end == ends[-1]
        entry = final.get(end) if keep_final else None
        shared_entry = (*shared_key, end) if shared is not None and entry is None and end < width else None
        keep_shared = False
        if shared_entry is not None:
            entry, keep_shared = shared.take(shared_entry)
        if entry is None:
            with decode_span("prefix_table"):
                if end >= width:
                    gram, moment = accumulate(gram, moment, raw, gates, values, previous, end, omega)
                    previous = end
                table = table_at(raw, gates, values, end, omega, ridge_width, ridge_floor, gram, moment,
                                 precomputed=precomputed)
                entry = (table, torch.linalg.vector_norm(table) if keep_final or keep_shared else None)
        if keep_final:
            final[end] = entry
        if keep_shared:
            shared.keep(shared_entry, entry)
        read, bound = project(query[start:start + count], *entry)
        output.append(read)
        norm.append(bound.expand(count, 1))
        start += count
    return torch.cat(output), torch.cat(norm)


class CausalRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, raw, gates, values, ends, omega, ridge_width, ridge_floor):
        ctx.save_for_backward(query, raw, gates, values, omega)
        ctx.ends, ctx.ridge = ends, (ridge_width, ridge_floor)
        return read_prefixes(query, raw, gates, values, ends, omega, *ctx.ridge, hoist_dual=False)

    @staticmethod
    def backward(ctx, read_grad, bound_grad):
        query, *sources, omega = ctx.saved_tensors
        grads = [torch.zeros_like(t) for t in (query, *sources)]
        start = 0
        # Recompute a single prefix at a time so backward never keeps a stack of factors.
        for end, count in Counter(ctx.ends).items():
            stop = start + count
            if end:
                with torch.enable_grad():
                    local = [query[start:stop], *(source[:end] for source in sources)]
                    local = [x.detach().requires_grad_() for x in local]
                    table = table_at(*local[1:], end, omega, *ctx.ridge)
                    read, bound = project(local[0], table)
                    delta = torch.autograd.grad((read, bound), local,
                                                (read_grad[start:stop], bound_grad[start:stop].sum()))
                grads[0][start:stop] = delta[0]
                for grad, part in zip(grads[1:], delta[1:], strict=True):
                    grad[:end].add_(part)
            start = stop
        return *grads, None, None, None, None


@dataclass
class SharedPrefillTables:
    remaining: dict
    limit: int
    table_bytes: int
    tables: dict = field(default_factory=dict)
    peak_bytes: int = 0
    hits: int = 0
    misses: int = 0

    @classmethod
    def for_batches(cls, batches, byte_limit, width, value_width):
        table_bytes = (width * value_width + 1) * 8
        limit = max(0, byte_limit // table_bytes)
        if not limit:
            return cls({}, limit, table_bytes)
        uses = defaultdict(list)
        step = 0
        for rows in batches:
            rows = tuple((writes, tuple(dict.fromkeys(ends))) for writes, ends in rows)
            for landing, depth in enumerate((0, 1, 2, 2)):
                for writes, ends in rows:
                    # Post already has the last table in its request-local cache.
                    for end in (ends[:-1] if landing == 3 else ends):
                        if 0 < end < width:
                            uses[id(writes), depth, end].append(step)
                            step += 1

        active = [0] * step
        intervals = [(key, a, b) for key, steps in uses.items() for a, b in zip(steps, steps[1:])]
        # Prioritize expensive solves; capacity can be reused across disjoint intervals.
        intervals.sort(key=lambda item: (-item[0][2], item[2] - item[1]))
        selected = set()
        for _, a, b in intervals:
            if max(active[a:b]) < limit:
                selected.add(a)
                active[a:b] = [n + 1 for n in active[a:b]]
        return cls({key: deque(s in selected for s in steps) for key, steps in uses.items()
                    if any(s in selected for s in steps)}, limit, table_bytes)

    def take(self, key):
        steps = self.remaining.get(key)
        keep = steps.popleft() if steps else False
        if steps is not None and not steps:
            del self.remaining[key]
        entry = self.tables.pop(key, None)
        self.hits += entry is not None
        self.misses += entry is None
        return entry, keep

    def keep(self, key, entry):
        if len(self.tables) < self.limit:
            self.tables[key] = entry
            self.peak_bytes = max(self.peak_bytes, len(self.tables) * self.table_bytes)


@dataclass(frozen=True)
class PrefixRead:
    writes: object
    ends: tuple[int, ...]
    omega: torch.Tensor | None
    ridge: tuple
    cache: dict = field(default_factory=dict, compare=False)
    shared: SharedPrefillTables | None = field(default=None, compare=False)
    hoist_dual: bool = False

    def read(self, depth, query):
        writes = self.writes
        omega = None if self.omega is None else self.omega[depth]
        args = (query, writes.features[depth], writes.gates[depth], writes.values[depth], self.ends, omega, *self.ridge)
        if torch.is_grad_enabled():
            return CausalRead.apply(*args)
        with decode_span("causal_ridge_read"):
            return read_prefixes(*args, final=self.cache.setdefault(depth, {}), shared=self.shared,
                                 shared_key=(id(self.writes), depth), hoist_dual=self.hoist_dual)

    def sized(self, width, *, left=False):
        if left:
            ends = (0,) * (width - len(self.ends)) + self.ends
        else:
            ends = self.ends + (self.ends[-1],) * (width - len(self.ends))
        return PrefixRead(self.writes, ends, self.omega, self.ridge, self.cache, self.shared, self.hoist_dual)

    def last(self):
        return PrefixRead(self.writes, self.ends[-1:], self.omega, self.ridge, self.cache, hoist_dual=self.hoist_dual)


@dataclass(frozen=True)
class HybridDelivery:
    rows: tuple[PrefixRead, ...]

    def read(self, depth, query):
        return tuple(torch.stack(parts) for parts in zip(
            *(row.read(depth, q) for row, q in zip(self.rows, query, strict=True)), strict=True))
