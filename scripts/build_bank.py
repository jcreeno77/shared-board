"""Build a split-evidence passage JSONL bank (synthetic toy bank or Wikimedia Wikipedia)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

from shared_board.data.split_evidence_realistic import Job, PassageEpisode, SCOPES, passage_episodes


_FIRST_NAMES = (
    "Elena", "Marcus", "Sora", "Nadia", "Tomas", "Priya", "Lukas", "Amara",
    "Kenji", "Clara", "Mateo", "Hanna", "Darius", "Freya", "Rohan", "Yuki",
    "Caleb", "Mina", "Victor", "Ingrid", "Samir", "Tessa", "Julian", "Keiko",
)
_LAST_NAMES = (
    "Vance", "Okafor", "Lindholm", "Takahashi", "Kowalski", "Menendez", "Patel", "Solberg",
    "Nakamura", "Rostova", "Alvarez", "Mercer", "Chandra", "Sorensen", "Keller", "Haddad",
    "Morales", "Ferreira", "Osei", "Bergstrom", "Bhattacharya", "Novak", "Castillo", "Sato",
)
_CITIES = (
    "Bristol", "Antwerp", "Sendai", "Cordoba", "Bergen", "Trieste", "Ghent", "Nagano",
    "Zaragoza", "Aarhus", "Verona", "Kobe", "Bilbao", "Uppsala", "Palermo", "Sapporo",
    "Malaga", "Odense", "Bologna", "Fukuoka", "Toledo", "Turku", "Padua", "Kanazawa",
    "Genoa", "Tallinn", "Brescia", "Okayama", "Granada", "Tartu", "Modena", "Aomori",
)
_FIELDS = (
    "architectural historian", "marine botanist", "acoustic engineer", "cartographer",
    "textile conservator", "radio astronomer", "paleoclimatologist", "clockmaker",
)


def build_synthetic_episodes(num_episodes: int, *, seed: int = 42) -> list[dict]:
    """Generate clean, self-contained 4-agent split-evidence episodes with zero downloads."""
    rng = random.Random(seed)
    names = [f"{f} {l}" for f in _FIRST_NAMES for l in _LAST_NAMES]
    rng.shuffle(names)
    kinds = tuple(SCOPES)
    rows: list[dict] = []
    cursor = 0
    for ep_idx in range(num_episodes):
        if cursor + 4 > len(names):
            rng.shuffle(names)
            cursor = 0
        chosen_names = names[cursor : cursor + 2]
        cursor += 2
        cities = rng.sample(_CITIES, 2)
        kind = kinds[ep_idx % len(kinds)]
        scopes = SCOPES[kind]

        excerpts = []
        bios = []
        for idx, (name, city) in enumerate(zip(chosen_names, cities, strict=True)):
            field = _FIELDS[(ep_idx * 2 + idx) % len(_FIELDS)]
            year = 1945 + ((ep_idx * 7 + idx * 13) % 50)
            excerpts.append(
                f"Archival note #{ep_idx:04d}-{idx}: {name} contributed three cataloged manuscripts "
                f"as a {field} during the {year} survey."
            )
            bios.append(
                f"{name}\n{name} (born in {city}, {year - 28}) was a noted {field} whose field "
                f"notebooks are preserved in regional archives."
            )

        texts: list[str] = []
        answers: list[str] = []
        for idx, (bio, city, (q_scope, r_scope)) in enumerate(zip(bios, cities, scopes, strict=True)):
            ex_order = rng.sample(excerpts, len(excerpts))
            requester = (
                f"{q_scope}, where was the person it covers born? Give only the birthplace. "
                f"Here are the excerpts under review.\n\n" + "\n\n".join(ex_order)
            )
            researcher = f"{r_scope}: check the biographical source below.\n\n{bio}"
            texts.extend((requester, researcher))
            answers.append(city)

        order = rng.sample(range(4), 4)
        jobs = tuple(Job(order.index(2 * i), order.index(2 * i + 1), answers[i]) for i in range(2))
        ep = PassageEpisode(
            agent_texts=tuple(texts[i] for i in order),
            jobs=jobs,
            kind=kind,
            anchor=rng.randrange(2),
            block_id=f"synth-{ep_idx:05d}",
            cluster=f"synth-{ep_idx:05d}",
            source_ids=(f"synth-{ep_idx:05d}-0", f"synth-{ep_idx:05d}-1"),
        )
        fixtures = [{"family": "passage", "aliases": [job.answer]} for job in jobs]
        rows.append({
            "agent_texts": list(ep.agent_texts),
            "jobs": [asdict(j) for j in ep.jobs],
            "kind": ep.kind,
            "anchor": ep.anchor,
            "block_id": ep.block_id,
            "cluster": ep.cluster,
            "source_ids": list(ep.source_ids),
            "fixtures": fixtures,
            "family": "passage",
        })
    return rows


def build_wikipedia_episodes(blocks_limit: int, *, seed: int = 42) -> list[dict]:
    """Stream public Wikimedia Wikipedia (20231101.en) and build realistic passage episodes."""
    from datasets import load_dataset
    from shared_board.data.split_evidence_natural import passage_blocks, wiki_people

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    people = list(wiki_people(ds, limit=max(64, blocks_limit * 8)))
    blocks = list(passage_blocks(people))[:blocks_limit]
    rows: list[dict] = []
    for ep in passage_episodes(blocks, realistic_distractors=True, seed=seed):
        fixtures = [{"family": "passage", "aliases": [job.answer]} for job in ep.jobs]
        rows.append({
            "agent_texts": list(ep.agent_texts),
            "jobs": [asdict(j) for j in ep.jobs],
            "kind": ep.kind,
            "anchor": ep.anchor,
            "block_id": ep.block_id,
            "cluster": ep.cluster,
            "source_ids": list(ep.source_ids),
            "fixtures": fixtures,
            "family": "passage",
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build a split-evidence passage JSONL bank.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Generate a zero-download synthetic bank.")
    mode.add_argument("--wikipedia", action="store_true", help="Stream public Wikimedia Wikipedia passages.")
    p.add_argument("--episodes", type=int, default=64, help="Episode count (synthetic) or block count (wikipedia).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    rows = (
        build_synthetic_episodes(args.episodes, seed=args.seed)
        if args.synthetic
        else build_wikipedia_episodes(args.episodes, seed=args.seed)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} episodes to {args.out}")


if __name__ == "__main__":
    main()
