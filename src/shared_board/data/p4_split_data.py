"""Shared deterministic bank verification, exposure digest, and causal tick scheduling.

Used by both the bounded primal P4 split-evidence trainer (`p4_bounded_split_fit.py`)
and the parameter-matched trained text baseline (`p4_matched_text_fit.py`) so both
arms consume the exact same episodes, stream seeds, requester IDs, and targets.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from shared_board.data.p4_realistic_eval import Example, load_bank
from shared_board.p4_realistic_runner import Stream


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_bank_manifest(
    manifest_path: Path,
    expected_sha256: str,
    *,
    output_limit: int,
) -> dict[str, Path]:
    """Verify a frozen split-evidence bank manifest and every referenced JSONL file."""
    manifest_path = Path(manifest_path)
    actual = file_sha256(manifest_path)
    if actual != expected_sha256:
        raise ValueError(f"bank manifest SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen" or manifest.get("unresolved"):
        raise ValueError("bank manifest is not frozen or has unresolved items")
    if manifest.get("output_limit") != output_limit:
        raise ValueError(
            f"bank output_limit {manifest.get('output_limit')} does not match requested {output_limit}"
        )
    paths: dict[str, Path] = {}
    for filename, entry in manifest["outputs"].items():
        path = manifest_path.with_name(filename)
        digest = file_sha256(path)
        if digest != entry["sha256"]:
            raise ValueError(f"bank artifact SHA-256 mismatch for {filename}: {digest} != {entry['sha256']}")
        paths[path.stem] = path
    return paths


def load_verified_splits(
    manifest_path: Path,
    expected_sha256: str,
    *,
    output_limit: int,
    splits: Sequence[str] | None = None,
) -> dict[str, list[Example]]:
    """Load requested splits from a verified bank manifest."""
    paths = verify_bank_manifest(manifest_path, expected_sha256, output_limit=output_limit)
    names = tuple(paths) if splits is None else tuple(splits)
    missing = [name for name in names if name not in paths]
    if missing:
        raise ValueError(f"bank manifest missing splits: {', '.join(missing)}")
    return {name: list(load_bank(paths[name])) for name in names}


def _update_rng(seed: int, update: int) -> random.Random:
    if update < 1:
        raise ValueError(f"update must be >= 1, got {update}")
    digest = hashlib.sha256(f"p4-split-v1:{seed}:{update}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@dataclass(frozen=True)
class SampledEpisode:
    index: int
    stream_seed: int
    example: Example


def episode_batch(
    examples: Sequence[Example],
    *,
    seed: int,
    update: int,
    worlds_per_update: int,
) -> list[SampledEpisode]:
    """Deterministically draw `worlds_per_update` episodes without replacement within an update.

    Keyed on `(seed, update)` so distinct fit seeds draw distinct training streams
    (lesson F230) and checkpoint resumes reproduce identical updates.
    """
    if worlds_per_update < 1:
        raise ValueError("worlds_per_update must be positive")
    if worlds_per_update > len(examples):
        raise ValueError(
            f"worlds_per_update ({worlds_per_update}) exceeds bank size ({len(examples)})"
        )
    rng = _update_rng(seed, update)
    indices = rng.sample(range(len(examples)), worlds_per_update)
    return [
        SampledEpisode(index=idx, stream_seed=rng.randrange(1 << 31), example=examples[idx])
        for idx in indices
    ]


def target_token_ids(tokenizer: Any, answer: str, *, output_limit: int) -> tuple[int, ...]:
    """Encode an answer with terminating EOS, matching native P4 supervision."""
    tokens = (*tokenizer.encode(answer, add_special_tokens=False), tokenizer.eos_token_id)
    if len(tokens) > output_limit:
        raise ValueError(f"answer length {len(tokens)} exceeds output_limit {output_limit}")
    return tokens


def exposure_digest(
    examples: Sequence[Example],
    tokenizer: Any,
    *,
    seed: int,
    updates: int,
    worlds_per_update: int,
    output_limit: int,
    start_update: int = 1,
) -> str:
    """Ordered SHA-256 over episodes, stream seeds, requester IDs, and answer+EOS targets."""
    if updates < start_update:
        raise ValueError("updates must be >= start_update")
    hasher = hashlib.sha256()
    for update in range(start_update, updates + 1):
        batch = episode_batch(
            examples,
            seed=seed,
            update=update,
            worlds_per_update=worlds_per_update,
        )
        rows = [
            [
                item.index,
                item.stream_seed,
                [
                    [job.requester, list(target_token_ids(tokenizer, job.answer, output_limit=output_limit))]
                    for job in item.example.episode.jobs
                ],
            ]
            for item in batch
        ]
        hasher.update(json.dumps([update, rows], separators=(",", ":")).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


@dataclass(frozen=True)
class TickSchedule:
    """Simultaneous peer writes grouped by global causal tick.

    Snapshot 0 is the all-zero board. Snapshot `k + 1` includes all writes at
    `ticks[0..k]`. A read at global tick `t` sees strictly `write_tick < t`,
    i.e. snapshot index `bisect_left(ticks, t)`.
    """

    ticks: tuple[int, ...]
    writes: tuple[tuple[tuple[int, int], ...], ...]

    def snapshot_index(self, read_tick: int) -> int:
        return bisect_left(self.ticks, read_tick)

    def snapshot_indices(self, read_ticks: Sequence[int]) -> list[int]:
        return [bisect_left(self.ticks, int(t)) for t in read_ticks]


def peer_tick_schedule(
    streams: Sequence[Stream],
    *,
    exclude_seats: Collection[int] = (),
) -> TickSchedule:
    """Group all writes from non-excluded peers by global tick (ascending)."""
    excluded = frozenset(exclude_seats)
    by_tick: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for seat, stream in enumerate(streams):
        if seat in excluded:
            continue
        for write_pos in range(stream.write_count):
            by_tick[stream.ticks[write_pos + 1]].append((seat, write_pos))
    ordered_ticks = tuple(sorted(by_tick))
    ordered_writes = tuple(tuple(by_tick[t]) for t in ordered_ticks)
    return TickSchedule(ticks=ordered_ticks, writes=ordered_writes)
