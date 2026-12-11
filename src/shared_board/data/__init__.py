"""Split-evidence passage benchmark, dataset loader, and evaluation controls."""

from shared_board.data.p4_realistic_eval import (
    Example,
    MODES,
    evaluate,
    load_bank,
    peer_state,
)
from shared_board.data.scoring import normalize_number, normalize_text, score
from shared_board.data.split_evidence_realistic import Job, PassageEpisode, SCOPES

__all__ = [
    "Example",
    "Job",
    "MODES",
    "PassageEpisode",
    "SCOPES",
    "evaluate",
    "load_bank",
    "normalize_number",
    "normalize_text",
    "peer_state",
    "score",
]
