"""PORT with wider addresses: nested random Fourier features and an exact dual least-squares solve.

A registration with `port_capacity: {"multiplier": m, "feature_seed": s}` keeps the PORT entry (frozen host, learned
256-coordinate addresses, frozen 128-channel token values, gates, read points and read normalization) and maps each
depth's address a to 256·m fixed feature coordinates φ(a) = [cos(aΩ), sin(aΩ)] / √(128·m), so ‖φ(a)‖ = 1 at every
width. Ω is Gaussian with a fixed bandwidth, seeded independently of training and shared by reads and writes at each
depth; a narrower basis is the first columns of a wider one. Multiplier 1 is the matched nonlinear control.

Each prefix's table W = (ΦᵀGΦ + λI)⁻¹ΦᵀGV (G the gates of the visible writes, λ = 1e-4 · Σ g‖φ‖² / 256, the parent's
ridge at its 256 width) is never formed. With K = ΦΦᵀ the push-through identity gives W = ΦᵀB, B = G(KG + λI)⁻¹V,
so a read is (φ(q)Φᵀ)B and ‖W‖² = Σ B ⊙ KB. The solves are writes × writes, in FP64 on the fit's device. For one
hundred agents the canonical state is still the per-depth pair (ΦᵀGΦ, ΦᵀGV) of additive statistics, independent of
the agent count; this dual form is an equivalent short-prefix implementation of it.
"""

import math
import os
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

DEPTHS, KEYS, VALUES = (0, 7, 14), 256, 128
MULTIPLIERS = (1, 4, 10, 25, 32, 50, 100)
BLOCK = KEYS // 2  # frequencies per multiplier step; equal sequential draws keep narrower bases nested in wider ones
BANDWIDTH = 8.  # kernel width; initial addresses have norm near 9, so initial phases are about one radian
RIDGE = 1e-4  # the parent's diagonal-mean multiplier, applied at the baseline width KEYS
SOLVE_BYTES = int(os.environ.get("SHARED_BOARD_SOLVE_BYTES", 1 << 26))  # FP64 bytes of one chunk of prefix systems
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def checked(spec):
    if (type(spec) is not dict or spec.keys() != {"multiplier", "feature_seed"}
            or type(spec["multiplier"]) is not int or spec["multiplier"] not in MULTIPLIERS
            or type(spec["feature_seed"]) is not int):
        raise ValueError(f"port_capacity must be {{multiplier: one of {MULTIPLIERS}, feature_seed: integer}}")
    return spec


def basis(multiplier, feature_seed):
    """Frequencies (depths, KEYS, BLOCK · multiplier); depth d draws from its own generator seeded feature_seed + d."""
    depths = []
    for depth in DEPTHS:
        generator = torch.Generator().manual_seed(feature_seed + depth)
        depths.append(torch.cat([torch.randn(KEYS, BLOCK, generator=generator) for _ in range(multiplier)], 1))
    return torch.stack(depths) / BANDWIDTH


def fourier(address, omega):
    phase = address @ omega
    return torch.cat((phase.cos(), phase.sin()), -1) / math.sqrt(omega.shape[-1])


def safe_sqrt(square):
    # A zero norm (an empty prefix) gets a zero gradient instead of 0 · inf.
    positive = square > 0
    return torch.where(positive, torch.where(positive, square, 1.).sqrt(), 0.)


def ridge_policy(native_width, feature_width, pheromone_ridge):
    return (feature_width, 1e-3) if pheromone_ridge else (native_width, 1e-12)


def dual_solve(features, gates, values, ends, *, pheromone_ridge=False):
    """B (prefixes, depths, writes, VALUES) and ‖W‖ (prefixes, depths) for each prefix of `ends` visible writes.

    features (depths, writes, D), gates (depths, writes), values (depths, writes, VALUES). A write at or past a prefix's
    end enters that prefix only multiplied by zero, so neither its contents nor its gradient reach it.
    """
    features, gates, values = features.double(), gates.double(), values.double()
    count = features.shape[-2]
    if not count:
        return values.new_zeros((len(ends), len(DEPTHS), 0, VALUES)), values.new_zeros((len(ends), len(DEPTHS)))
    kernel = features @ features.mT
    squares = kernel.diagonal(dim1=-2, dim2=-1)
    eye = torch.eye(count, dtype=kernel.dtype, device=kernel.device)
    chunk = max(1, SOLVE_BYTES // (8 * len(DEPTHS) * count * count + 1))
    coefficients, norms = [], []
    for part in ends.split(chunk):
        seen = (torch.arange(count, device=kernel.device) < part[:, None]).to(kernel.dtype)
        gate = gates * seen[:, None]
        width, floor = ridge_policy(KEYS, features.shape[-1], pheromone_ridge)
        ridge = RIDGE * ((gate * squares).sum(-1) / width).clamp_min(floor)
        visible = kernel * (seen[:, None, :, None] * seen[:, None, None, :])
        system = visible * gate[..., None, :] + ridge[..., None, None] * eye
        solved, _ = torch.linalg.solve_ex(system, values * seen[:, None, :, None])
        coefficient = gate[..., None] * solved
        coefficients.append(coefficient)
        if features.shape[-1] < count:
            # The dual has a null space when writes outnumber coordinates. Contract the smaller
            # primal table to avoid subtracting large terms in its squared norm and gradient.
            square = (features.mT @ coefficient).square().sum((-2, -1))
        else:
            square = (coefficient * (visible @ coefficient)).sum((-2, -1))
        norms.append(safe_sqrt(square))
    return torch.cat(coefficients), torch.cat(norms)


@torch.no_grad()
def observe_reads(readouts, features, gates, values, useful, ends, counts):
    """The parent's useful-share and cancellation readouts of its gated [Gram | moment] sums, through the kernel."""
    features, gates, values = features.double(), gates.double(), values.double()
    kernel = features @ features.mT
    # ⟨g_i φ_i [φ_i; v_i]ᵀ, g_j φ_j [φ_j; v_j]ᵀ⟩ summed over depths
    pair = (gates[..., :, None] * gates[..., None, :] * kernel * (kernel + values @ values.mT)).sum(0)
    mass = pair.diagonal().clamp_min(0).sqrt().cumsum(0)
    mine = useful.to(pair.dtype)
    total = pair.cumsum(0).cumsum(1).diagonal().clamp_min(0).sqrt()
    kept = (pair * mine[:, None] * mine[None, :]).cumsum(0).cumsum(1).diagonal().clamp_min(0).sqrt()
    for end, reads in zip(ends.tolist(), counts.tolist(), strict=True):
        if end:
            readouts.observe_reads(total[end - 1], kept[end - 1], mass[end - 1], reads)


@dataclass(frozen=True)
class DualBoard:
    """Prefix boards in dual form, indexed like the parent's (prefixes, depths, KEYS, VALUES) tables.

    features (requests, depths, writes, D) holds each request's write features; prefix p reads row rows[p] with
    coefficients coef[p] (depths, writes, VALUES, FP64) and has logical table norm norm[p] (depths). A batch row's
    prefixes all belong to the request at its last position, or are the empty prefix, whose coefficients are zero.
    """
    features: torch.Tensor
    rows: torch.Tensor
    coef: torch.Tensor
    norm: torch.Tensor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, int) or torch.is_tensor(index) and index.dim() == 0:
            return self.table(index)
        index = torch.as_tensor(index, device=self.rows.device)
        return DualBoard(self.features, self.rows[index], self.coef[index], self.norm[index])

    def __iter__(self):
        return (self.table(i) for i in range(len(self)))

    @torch.no_grad()
    def table(self, index):
        """The logical (depths, D, VALUES) table ΦᵀB, for diagnostics and state RMS only."""
        return (self.features[self.rows[index]].double().mT @ self.coef[index]).float()

    def read(self, depth, query, indices):
        written = self.features[self.rows[indices[:, -1]], depth].double()
        # B is large along near-null kernel directions; FP64 keeps the cancellation that ΦᵀB hides out of the read.
        kernel = query.double() @ written.mT
        read = (kernel[..., None, :] @ self.coef[indices, depth]).squeeze(-2)
        return read.to(query.dtype), self.norm[indices, depth][..., None].to(query.dtype)

    @staticmethod
    def join(boards):
        width = max(board.coef.shape[-2] for board in boards)
        rows, offset = [], 0
        for board in boards:
            rows.append(board.rows + offset)
            offset += len(board.features)
        coef = [F.pad(board.coef, (0, 0, 0, width - board.coef.shape[-2])) for board in boards]
        first = boards[0]
        return DualBoard(
            torch.cat([F.pad(board.features, (0, 0, 0, width - board.features.shape[-2])) for board in boards]),
            torch.cat([first.rows.new_zeros(1), *rows]),
            torch.cat([coef[0].new_zeros((1, *coef[0].shape[1:])), *coef]),
            torch.cat([first.norm.new_zeros((1, *first.norm.shape[1:])), *(board.norm for board in boards)]))


@dataclass(frozen=True)
class DualWrites:
    ticks: torch.Tensor
    features: torch.Tensor
    values: torch.Tensor
    gates: torch.Tensor

    def tables(self, ticks, *, readouts=None, kinds=None):
        # Index zero is the empty prefix; searchsorted excludes the read tick.
        ends, indices = torch.searchsorted(self.ticks, ticks).unique(sorted=True, return_inverse=True)
        coef, norm = dual_solve(self.features, self.gates, self.values, ends)
        if readouts is not None:
            useful = self.ticks.new_tensor([kind == "useful_evidence" for kind in kinds], dtype=torch.bool)
            observe_reads(readouts, self.features, self.gates, self.values, useful, ends, torch.bincount(indices))
        return DualBoard(self.features[None], ends.new_zeros(len(ends)), coef, norm), indices


class ResidualProjection(torch.nn.Module):
    """Keep the original map and add a zero-initialized nonlinear map of the same shape."""

    def __init__(self, base, factor=2):
        super().__init__()
        if factor not in (2, 4):
            raise ValueError("expected a 2x or 4x projection")
        self.base = base
        # Copying preserves device, dtype and RNG state, including the seed's next random draw.
        self.delta = deepcopy(base)
        for parameter in self.delta.parameters():
            torch.nn.init.zeros_(parameter)
        if factor == 4:
            self.delta_tanh = deepcopy(self.delta)
            self.delta_softsign = deepcopy(self.delta)

    def forward(self, x):
        out = self.base(x) + F.silu(self.delta(x))
        if hasattr(self, "delta_tanh"):
            out = out + torch.tanh(self.delta_tanh(x)) + F.softsign(self.delta_softsign(x))
        return out


def double_interface(trainer, factor=2):
    for group in (trainer.write_keys, trainer.read_keys, trainer.write_gates, trainer.read_gates,
                  trainer.match_gates, trainer.residuals):
        for key, base in list(group.items()):
            group[key] = ResidualProjection(base, factor)
    return trainer

