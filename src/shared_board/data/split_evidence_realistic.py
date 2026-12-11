"""Passage episodes with jointly scored research jobs."""

import random
import re
from dataclasses import dataclass

from shared_board.data.split_evidence_natural import BIRTH

def validate_cycle(block):
    worlds = block["worlds"]
    if len(worlds) != 4:
        return False
    a, b, c, d = worlds
    if not (a["left"] == b["left"] != c["left"] == d["left"] and
            a["right"] == c["right"] != b["right"] == d["right"]):
        return False
    return len({w["answer"] for w in worlds}) == 4



SCOPES = {
    "parallel": (
        ("For the museum's new exhibition", "Research for the exhibition the museum is preparing"),
        ("For the library's oral-history collection", "Research for the oral histories the library is collecting"),
    ),
    "superseded": (
        ("For the exhibition plan the museum adopted in 2023", "Research for the museum's 2023 exhibition plan"),
        ("For the exhibition plan the museum adopted in 2018", "Research for the museum's 2018 exhibition plan"),
    ),
    "wrong_scope": (
        ("For the railway museum's Riverside exhibition", "Research on Riverside at the railway museum"),
        ("For the maritime museum's Riverside exhibition", "Research on Riverside at the maritime museum"),
    ),
    "dead_end": (
        ("For the interview selected for the exhibition", "Research on the interview the exhibition will feature"),
        ("For our fact-check of the interview not selected for the exhibition",
         "Research on the reviewed interview that won't appear in the exhibition"),
    ),
}


@dataclass(frozen=True)
class Job:
    requester: int
    researcher: int
    answer: str


@dataclass(frozen=True)
class PassageEpisode:
    agent_texts: tuple[str, ...]
    jobs: tuple[Job, ...]
    kind: str
    anchor: int
    block_id: str
    cluster: str
    source_ids: tuple[str, ...]

    def model_input(self, agent):
        return self.agent_texts[agent]


def mentions(text, name):
    return re.search(rf"(?<![\w'’-]){re.escape(name)}(?![\w'’-])", text, re.IGNORECASE) is not None


def source_pair(world):
    excerpts = world["left"].split("\n\n")
    biographies = world["right"].split("\n\n")
    matches = [
        (excerpt, biography)
        for excerpt in excerpts
        for biography in biographies
        if mentions(excerpt, biography.split("\n", 1)[0])
    ]
    if len(excerpts) != 2 or len(biographies) != 2 or len(matches) != 1:
        raise ValueError("expected exactly one name joining the passage halves")
    excerpt, biography = matches[0]
    city = BIRTH.search(biography)
    if city is None or city[1] != world["answer"]:
        raise ValueError("joined biography does not contain the passage answer")
    return excerpt, biography, world["answer"]


def four_job_episodes(blocks, *, seed):
    order = sorted(blocks, key=lambda block: block["id"])
    random.Random(seed).shuffle(order)
    for first in range(0, len(order) - 1, 2):
        pair = order[first:first + 2]
        if any(block["family"] != "passage" or not validate_cycle(block) for block in pair):
            raise ValueError("expected two four-world passage blocks")
        records = [tuple(map(source_pair, block["worlds"])) for block in pair]
        all_records = (*records[0], *records[1])
        names = {bio.splitlines()[0].casefold() for _, bio, _ in all_records}
        answers = {answer.casefold() for _, _, answer in all_records}
        if len(names) != 8 or len(answers) != 8:
            continue
        block_id = "/".join(block["id"] for block in pair)
        source_ids = tuple(sorted({source["id"] for block in pair for source in block["sources"]}))
        fixtures = {world["answer"]: world["fixture"] for block in pair for world in block["worlds"]}
        kinds = tuple(SCOPES)
        for offset, kind in enumerate(kinds):
            rng = random.Random(f"{seed}:{block_id}:{kind}")
            scopes = SCOPES[kind] + SCOPES[kinds[(offset + 1) % len(kinds)]]
            variants = []
            for group in records:
                chosen = rng.sample(group, len(group))
                texts = []
                for i, (_, biography, answer) in enumerate(chosen):
                    question_scope, research_scope = scopes[i]
                    excerpts = [record[0] for record in chosen[i // 2 * 2:i // 2 * 2 + 2]]
                    requester = (f"{question_scope}, where was the person it covers born? Give only the birthplace. "
                                 f"Here are the excerpts under review.\n\n" + "\n\n".join(rng.sample(excerpts, 2)))
                    researcher = f"{research_scope}: check the biographical source below.\n\n{biography}"
                    texts.extend((requester, researcher))
                if any(mentions(text, answer) for text in texts[::2] for _, _, answer in chosen):
                    break
                if any(mentions(text, answer) for i, text in enumerate(texts[1::2])
                       for j, (_, _, answer) in enumerate(chosen) if i != j):
                    break
                seats = rng.sample(range(len(texts)), len(texts))
                jobs = tuple(Job(seats.index(2 * i), seats.index(2 * i + 1), record[2])
                             for i, record in enumerate(chosen))
                episode = PassageEpisode(tuple(texts[i] for i in seats), jobs, kind, rng.randrange(len(jobs)),
                                         block_id, block_id, source_ids)
                variants.append((episode, [fixtures[job.answer] for job in jobs]))
            else:
                yield from variants


def passage_episodes(blocks, *, realistic_distractors=False, seed=0):
    """Read a single provenance partition; otherwise yield the original blocks unchanged."""
    if not realistic_distractors:
        yield from blocks
        return
    for block in blocks:
        if block["family"] != "passage" or not validate_cycle(block):
            raise ValueError("expected a four-world passage block")
        pairs = [source_pair(world) for world in block["worlds"]]
        sources = tuple(sorted(page["id"] for page in block["sources"]))
        for kind, scopes in SCOPES.items():
            rng = random.Random(f"{seed}:{block['id']}:{kind}")
            shuffled = rng.sample(pairs, len(pairs))
            for first in range(0, len(shuffled), 2):
                pair = shuffled[first:first + 2]
                texts, answers = [], []
                excerpts = [record[0] for record in pair]
                for (_, biography, answer), (question_scope, research_scope) in zip(pair, scopes, strict=True):
                    excerpt_text = "\n\n".join(rng.sample(excerpts, len(excerpts)))
                    question = (f"{question_scope}, where was the person it covers born? Give only the birthplace. "
                                f"Here are the excerpts under review.\n\n{excerpt_text}")
                    research = f"{research_scope}: check the biographical source below.\n\n{biography}"
                    texts.extend((question, research))
                    answers.append(answer)
                if any(mentions(text, answer) for text in texts[::2] for answer in answers):
                    continue
                if any(mentions(texts[2 * (1 - i) + 1], answer) for i, answer in enumerate(answers)):
                    continue
                order = rng.sample(range(len(texts)), len(texts))
                jobs = tuple(Job(order.index(2 * i), order.index(2 * i + 1), answer)
                             for i, answer in enumerate(answers))
                yield PassageEpisode(tuple(texts[i] for i in order), jobs, kind, rng.randrange(len(jobs)),
                                     block["id"], block.get("cluster", block["id"]), sources)
