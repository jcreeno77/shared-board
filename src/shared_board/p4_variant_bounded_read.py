"""Bounded write-space fast path for the scalar-ridge primal read."""

from dataclasses import replace
from functools import partial

import torch
from shared_board.p4_realistic_capacity import recompute
from shared_board.p4_taylor_variants import dispatch_features
from shared_board.p4_variant_fp32_ir import FP32VariantPrimalPrefix
from shared_board.ridge_primitives import KEYS, RIDGE, safe_sqrt
from torch.nn.utils.rnn import pad_sequence

MAX_FAST_WRITES = 512
CHUNK_BYTES = 32 << 20


def cholesky_read(system, rhs, hit_rhs):
    factor, _ = torch.linalg.cholesky_ex(system, check_errors=False)
    half = torch.linalg.solve_triangular(factor, rhs, upper=False)
    solved = torch.linalg.solve_triangular(factor.mT, half, upper=True)
    hit = None
    if hit_rhs is not None:
        half_hit = torch.linalg.solve_triangular(factor, hit_rhs, upper=False)
        hit = half_hit.square().sum(dim=-2)
    return solved, hit


class BoundedWritePrimalPrefix(FP32VariantPrimalPrefix):
    _cholesky_read = staticmethod(cholesky_read)

    @staticmethod
    def _metadata(values, device, dtype):
        return torch.tensor(values, device=device, dtype=dtype)

    def sized(self, width, *, left=False):
        pad = width - len(self.ends)
        ends = (0,) * pad + self.ends if left else self.ends + (self.ends[-1],) * pad
        return replace(self, ends=ends)

    def last(self):
        return replace(self, ends=self.ends[-1:])

    def read_full(self, depth, query_addr, *, return_wiener=False):
        if not self.ends or not 0 < self.ends[-1] <= MAX_FAST_WRITES:
            return super().read_full(depth, query_addr, return_wiener=return_wiener)
        writes = self.writes
        size = self.ends[-1]
        addr = writes.features[depth][:size]
        gates = writes.gates[depth][:size].double()
        values = writes.values[depth][:size].double()
        props = {
            "kernel_mode": self.kernel_mode,
            "groups": self.groups,
            "tau": self.tau,
        }
        features = dispatch_features(addr.double(), **props)
        gram = features @ features.mT
        stops = list(self._stops())
        empty = stops.pop(0)[2] if stops[0][0] == 0 else 0
        query = dispatch_features(query_addr[empty:].double(), **props) @ features.mT
        # Account for the dense system, its factor, and the wide value RHS.
        per_stop = 8 * (3 * size * size + 4 * size * values.shape[-1])
        chunk_size = max(1, CHUNK_BYTES // per_stop)
        outputs = []
        for start in range(0, len(stops), chunk_size):
            chunk = stops[start : start + chunk_size]
            counts = tuple(end - begin for _, begin, end in chunk)
            ends = tuple(w for w, _, _ in chunk)
            solve = partial(
                self._read_dual_chunk,
                ends=ends,
                counts=counts,
                return_wiener=return_wiener,
            )
            width = ends[-1]
            outputs.append(
                recompute(
                    solve,
                    gram[:width, :width],
                    gates[:width],
                    values[:width],
                    query[chunk[0][1] - empty : chunk[-1][2] - empty, :width],
                )
            )
        return tuple(
            None
            if parts[0] is None
            else torch.cat(
                (query_addr.new_zeros((empty, parts[0].shape[-1])), *parts)
            ).to(query_addr.dtype)
            for parts in zip(*outputs, strict=True)
        )

    def _read_dual_chunk(
        self, gram, gates, values, kernel, *, ends, counts, return_wiener
    ):
        seen = (
            torch.arange(len(gates), device=gram.device)
            < self._metadata(ends, gram.device, gram.dtype)[:, None]
        )
        gate = gates * seen
        root = gates.clamp_min(1e-300).sqrt() * seen
        if self.fixed_ridge is None:
            ridge = RIDGE * ((gate * gram.diagonal()).sum(-1) / KEYS).clamp_min(1e-12)
        else:
            ridge = gram.new_full((len(ends),), self.fixed_ridge)
        system = root[:, :, None] * gram * root[:, None, :]
        system.diagonal(dim1=-2, dim2=-1).add_(ridge[:, None])
        # Solve all queries at a stop as RHS columns, without gathering a factor per token.
        k = pad_sequence(kernel.split(counts), batch_first=True)
        width = k.shape[1]
        keep = self._metadata(
            [i * width + j for i, n in enumerate(counts) for j in range(n)],
            gram.device,
            torch.long,
        )
        shape = k.shape[:2]
        solved, hit = self._cholesky_read(
            system,
            root[:, :, None] * values,
            root[:, :, None] * k.mT if self.need_hit else None,
        )
        coef = root[:, :, None] * solved
        fitted = gram @ coef
        norm = safe_sqrt((coef * fitted).sum((-1, -2)))

        def flatten(tensor):
            return tensor.flatten(0, 1).index_select(0, keep)

        value = flatten(k @ coef)
        bound = flatten(norm[:, None, None].expand(*shape, 1))
        if hit is not None:
            hit = flatten(hit.clamp(0, 1)[..., None])
        vrms = None
        if self.need_vrms:
            energy = values.square().mean(-1)
            ve = (gate * energy).sum(-1)
            vrms_sq = (
                (gate * energy.square()).sum(-1) / ve.clamp_min(1e-12)
                if self.content_weighted_vrms
                else ve / gate.sum(-1).clamp_min(1e-12)
            )
            vrms = flatten(safe_sqrt(vrms_sq)[:, None, None].expand(*shape, 1))
        result = (value, bound, hit, vrms)
        if return_wiener:
            wiener = gram.new_ones((len(ends), values.shape[-1]))
            if self.need_wiener:
                e_diag = gate @ values.square()
                fit = ((gate[:, :, None] * values) * fitted).sum(dim=-2)
                wiener = (fit / e_diag.clamp_min(1e-12)).clamp(0, 1)
            return (*result, flatten(wiener[:, None, :].expand(*shape, -1)))
        return result
