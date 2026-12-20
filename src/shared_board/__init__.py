"""Commutative MesaNet + Block-Taylor multipole shared-state board for frozen LLMs."""

from shared_board.board import SharedBoard
from shared_board.p4_realistic_runner import (
    DEFAULT_READ_LIMITER_TAU,
    DEPTHS,
    LANDINGS,
    SHAPE,
    VALUE_WIDTH,
    P4Runner,
    Stream,
)
from shared_board.p4_taylor_primal import TAYLOR_GROUPS, TAYLOR_TAU, TaylorPrimalP4Runner
from shared_board.p4_taylor_variants import (
    VariantTaylorP4Runner,
    dispatch_features,
    multipole_features,
    multipole_kernel,
    multipole_q15_features,
    variant_primal_moments,
    variant_primal_solve,
)
from shared_board.p4_variant_fp32_ir import FP32VariantTaylorP4Runner
from shared_board.ridge_primitives import DualBoard, KEYS, RIDGE, dual_solve, safe_sqrt
from shared_board.token_slot_bank import (
    TokenBankState,
    TokenSlotBank,
    fermi_dirac_waterfill,
    make_passage_tag,
    merge_post_bg_onto_live,
)

__all__ = [
    "DEFAULT_READ_LIMITER_TAU",
    "DEPTHS",
    "DualBoard",
    "FP32VariantTaylorP4Runner",
    "KEYS",
    "LANDINGS",
    "P4Runner",
    "RIDGE",
    "SHAPE",
    "SharedBoard",
    "Stream",
    "TAYLOR_GROUPS",
    "TAYLOR_TAU",
    "TaylorPrimalP4Runner",
    "TokenBankState",
    "TokenSlotBank",
    "VALUE_WIDTH",
    "VariantTaylorP4Runner",
    "dispatch_features",
    "dual_solve",
    "fermi_dirac_waterfill",
    "make_passage_tag",
    "merge_post_bg_onto_live",
    "multipole_features",
    "multipole_kernel",
    "multipole_q15_features",
    "safe_sqrt",
    "variant_primal_moments",
    "variant_primal_solve",
]
