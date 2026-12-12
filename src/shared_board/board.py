"""High-level, differentiable SharedBoard wrapper for the commutative MesaNet + Block-Taylor board.

Designed so researchers and engineers can drop an order-free, fixed-size shared memory
into any PyTorch model or multi-agent loop in a few lines of code without managing raw
primal moments or solver state by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from shared_board.p4_taylor_primal import TAYLOR_GROUPS, TAYLOR_TAU
from shared_board.p4_taylor_variants import (
    dispatch_features,
    variant_feature_width,
    variant_primal_moments,
    variant_primal_solve,
)
from shared_board.ridge_primitives import KEYS


@dataclass(frozen=True)
class SharedBoard:
    """Fixed-size, commutative FP64 primal board with ridge least-squares readback.

    All mutating operations (`write`, `merge`) return a new `SharedBoard` so PyTorch
    autograd gradients flow cleanly through keys, values, write gates, value gates, and
    queries. Because accumulation is pure addition, write order does not matter and
    independent boards merge via `board_a + board_b` or `SharedBoard.merge(...)`.
    """

    gram: torch.Tensor
    moment: torch.Tensor
    mass: torch.Tensor
    v_energy: torch.Tensor
    write_count: int = 0
    key_dim: int = KEYS
    kernel_mode: str = "multipole"
    groups: int = TAYLOR_GROUPS
    tau: float = TAYLOR_TAU
    fixed_ridge: float | None = None

    @classmethod
    def empty(
        cls,
        value_dim: int,
        *,
        key_dim: int = KEYS,
        kernel_mode: str = "multipole",
        groups: int = TAYLOR_GROUPS,
        tau: float = TAYLOR_TAU,
        fixed_ridge: float | None = None,
        device: torch.device | str | None = None,
    ) -> SharedBoard:
        """Create an empty board (`G = 0, H = 0`) that adds bitwise zero on every read."""
        if key_dim != KEYS:
            raise ValueError(f"key_dim must match KEYS={KEYS} for the Block-Taylor map (got {key_dim})")
        width = variant_feature_width(kernel_mode, groups=groups)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        return cls(
            gram=torch.zeros((width, width), dtype=torch.float64, device=dev),
            moment=torch.zeros((width, value_dim), dtype=torch.float64, device=dev),
            mass=torch.zeros((), dtype=torch.float64, device=dev),
            v_energy=torch.zeros((), dtype=torch.float64, device=dev),
            write_count=0,
            key_dim=key_dim,
            kernel_mode=kernel_mode,
            groups=groups,
            tau=tau,
            fixed_ridge=fixed_ridge,
        )

    @property
    def feature_dim(self) -> int:
        return int(self.gram.shape[-1])

    @property
    def value_dim(self) -> int:
        return int(self.moment.shape[-1])

    @property
    def rank_ceiling(self) -> int:
        """Linearly independent directions per board (2,416 for 16-head multipole)."""
        if self.kernel_mode == "multipole":
            return self.feature_dim - self.groups
        return self.feature_dim

    @property
    def memory_bytes(self) -> int:
        """Byte footprint of the fixed-size `(G, H)` primal matrices."""
        return (self.gram.numel() + self.moment.numel()) * self.gram.element_size()

    @property
    def is_empty(self) -> bool:
        return self.write_count == 0

    def write(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        write_gates: torch.Tensor | None = None,
        value_gates: torch.Tensor | None = None,
        chunk_size: int = 128,
    ) -> SharedBoard:
        """Return a new board with `(keys, values)` added into `(G, H)`.

        Args:
            keys: `(n, 256)` write addresses.
            values: `(n, value_dim)` payloads.
            write_gates: Optional `(n,)` write gate `g_i` controlling address weight in `G` and `H`.
                Defaults to ones.
            value_gates: Optional `(n,)` decoupled content gate `c_i` scaling only `H`.
                Setting `write_gates=1, value_gates=0` writes a null anchor (claims an address
                in `G` with silence in `H`).
        """
        if keys.ndim != 2 or keys.shape[-1] != self.key_dim:
            raise ValueError(f"keys must have shape (n, {self.key_dim}), got {tuple(keys.shape)}")
        if values.ndim != 2 or values.shape[0] != keys.shape[0] or values.shape[-1] != self.value_dim:
            raise ValueError(
                f"values must have shape ({keys.shape[0]}, {self.value_dim}), got {tuple(values.shape)}"
            )
        n = int(keys.shape[0])
        if n == 0:
            return self
        g = torch.ones((n,), dtype=keys.dtype, device=keys.device) if write_gates is None else write_gates
        if g.shape != (n,):
            raise ValueError(f"write_gates must have shape ({n},), got {tuple(g.shape)}")
        if value_gates is not None:
            if value_gates.shape != (n,):
                raise ValueError(f"value_gates must have shape ({n},), got {tuple(value_gates.shape)}")
            v_eff = values * value_gates[:, None]
        else:
            v_eff = values

        dg, dh, dm, de = variant_primal_moments(
            keys,
            g,
            v_eff,
            kernel_mode=self.kernel_mode,
            groups=self.groups,
            tau=self.tau,
            chunk_size=chunk_size,
        )
        return SharedBoard(
            gram=self.gram + dg,
            moment=self.moment + dh,
            mass=self.mass + dm,
            v_energy=self.v_energy + de,
            write_count=self.write_count + n,
            key_dim=self.key_dim,
            kernel_mode=self.kernel_mode,
            groups=self.groups,
            tau=self.tau,
            fixed_ridge=self.fixed_ridge,
        )

    def __add__(self, other: SharedBoard) -> SharedBoard:
        """Commutatively merge two boards built with the same geometry (`G1 + G2, H1 + H2`)."""
        if not isinstance(other, SharedBoard):
            return NotImplemented
        if (
            self.key_dim != other.key_dim
            or self.value_dim != other.value_dim
            or self.kernel_mode != other.kernel_mode
            or self.groups != other.groups
        ):
            raise ValueError("Cannot merge SharedBoards with different geometries")
        return SharedBoard(
            gram=self.gram + other.gram,
            moment=self.moment + other.moment,
            mass=self.mass + other.mass,
            v_energy=self.v_energy + other.v_energy,
            write_count=self.write_count + other.write_count,
            key_dim=self.key_dim,
            kernel_mode=self.kernel_mode,
            groups=self.groups,
            tau=self.tau,
            fixed_ridge=self.fixed_ridge if self.fixed_ridge is not None else other.fixed_ridge,
        )

    @classmethod
    def merge(cls, boards: Iterable[SharedBoard]) -> SharedBoard:
        """Commutatively merge any non-empty iterable of compatible boards."""
        it = iter(boards)
        try:
            acc = next(it)
        except StopIteration as exc:
            raise ValueError("SharedBoard.merge requires at least one board") from exc
        for board in it:
            acc = acc + board
        return acc

    def solve(self) -> torch.Tensor:
        """Solve `(G + lambda*I) W = H` in FP64 and return `W` of shape `(feature_dim, value_dim)`."""
        if self.is_empty:
            return torch.zeros_like(self.moment)
        table, *_ = variant_primal_solve(
            self.gram,
            self.moment,
            self.mass,
            self.v_energy,
            fixed_ridge=self.fixed_ridge,
        )
        return table

    def read(self, queries: torch.Tensor, *, table: torch.Tensor | None = None) -> torch.Tensor:
        """Query the board at `queries` (`(..., 256)`) and return `(..., value_dim)` predictions.

        When the board is empty, returns exact bitwise zeros with the same device and dtype
        as `queries`. Pass a precomputed `table = board.solve()` to reuse one Cholesky solve
        across many query batches.
        """
        if queries.shape[-1] != self.key_dim:
            raise ValueError(f"queries last dim must be {self.key_dim}, got {queries.shape[-1]}")
        out_shape = (*queries.shape[:-1], self.value_dim)
        if self.is_empty:
            return queries.new_zeros(out_shape)
        w = self.solve() if table is None else table
        flat_q = queries.reshape(-1, self.key_dim).double()
        phi_q = dispatch_features(flat_q, kernel_mode=self.kernel_mode, groups=self.groups, tau=self.tau)
        out = (phi_q @ w).reshape(out_shape)
        return out.to(dtype=queries.dtype)
