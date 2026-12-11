"""Replay scored jobs with and without their peers' shared writes."""

import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import torch

from shared_board.p4_realistic_runner import SHAPE, Stream, paired_streams, scope_control
from shared_board.data.split_evidence_realistic import Job, PassageEpisode
from shared_board.data.scoring import score


TEXT_MODES = ("text", "text-legacy")
FEWSHOT_MODE = "text-fewshot"
MODES = ("real", "private", "zero", "donor", *TEXT_MODES, "swap", "delete-own", "delete-other", "singleton")


@dataclass(frozen=True)
class Example:
    episode: PassageEpisode
    fixtures: tuple
    family: str
    control_texts: tuple | None = None

    def streams(self, tokenizer, seed, arm):
        texts = self.episode.agent_texts
        control = self.control_texts
        if len(self.episode.jobs) > 2:
            if arm != "realistic" or control is not None:
                raise ValueError("multi-job episodes require the unlabelled renderer without a control prompt")
            control = texts
        if control is None:
            control = scope_control(self.episode) if self.family == "passage" else texts
        return paired_streams(texts, control, tokenizer, seed)[arm == "independent"]


def load_bank(path):
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            yield Example(PassageEpisode(tuple(row["agent_texts"]), tuple(Job(**j) for j in row["jobs"]),
                                         row["kind"], row["anchor"], row["block_id"], row["cluster"],
                                         tuple(row["source_ids"])), tuple(row["fixtures"]), row["family"],
                          tuple(row["control_texts"]) if "control_texts" in row else None)


def legacy_text_stream(request, peers):
    ids = (*request.ids, *(token for peer in peers for token in peer.ids[1:]))
    return Stream(ids, tuple(range(len(ids))))


def text_stream(tokenizer, request, peers, question, *, instruction=None):
    separator = tokenizer.encode("\n\n---\n\n", add_special_tokens=False)
    footer = f"Question: {question}\nAnswer:"
    if instruction:
        footer = f"{instruction}\n{footer}"
    cue = tokenizer.encode(f"\n\n{footer}", add_special_tokens=False)
    ids = (*request.ids, *(token for peer in peers for token in (*separator, *peer.ids[1:])), *cue)
    return Stream(ids, tuple(range(len(ids))))


def text_replays(tokenizer, example, streams, job, finish):
    request = streams[job.requester]
    peers = tuple(stream for seat, stream in enumerate(streams) if seat != job.requester)
    header, _, body = example.episode.agent_texts[job.requester].partition("\n\n")
    if example.family == "arithmetic" and body:
        fixed = text_stream(tokenizer, request, peers, body, instruction=header)
    else:
        fixed = text_stream(tokenizer, request, peers, header)
    legacy = legacy_text_stream(request, peers)
    return {mode: (stream, max(finish, stream.ticks[-1] + 1), None)
            for mode, stream in zip(TEXT_MODES, (fixed, legacy), strict=True)}


def bare_question(example, job):
    header, _, body = example.episode.agent_texts[job.requester].partition("\n\n")
    if example.family == "arithmetic" and body:
        header = body.rpartition(". ")[2]
    question, mark, _ = header.partition("?")
    return question + mark


def fewshot_demonstrations(train):
    example = train[0]
    context = "\n\n---\n\n".join(example.episode.agent_texts[job.researcher] for job in example.episode.jobs)
    return "\n\n".join(
        f"Context:\n{context}\n\nQuestion: {bare_question(example, job)}\nAnswer: {job.answer}"
        for job in example.episode.jobs
    )


def fewshot_request(tokenizer, example, job, demonstrations, *, swapped_evidence=None):
    packets = list(example.episode.agent_texts)
    if swapped_evidence is not None:
        for original, alternate in zip(example.episode.jobs, swapped_evidence.episode.jobs, strict=True):
            header = packets[original.researcher].partition("\n\n")[0]
            body = swapped_evidence.episode.agent_texts[alternate.researcher].partition("\n\n")[2]
            packets[original.researcher] = f"{header}\n\n{body}"
    context = "\n\n---\n\n".join((packets[job.requester], *(packet for i, packet in enumerate(packets)
                                                            if i != job.requester)))
    prompt = f"{demonstrations}\n\nContext:\n{context}\n\nQuestion: {bare_question(example, job)}\nAnswer:"
    ids = (tokenizer.bos_token_id, *tokenizer.encode(prompt, add_special_tokens=False))
    return Stream(ids, tuple(range(len(ids)))), len(ids), None


def peer_state(runner, streams, clocks, *, finish):
    fitted = []
    for stream, clock in zip(streams, clocks, strict=True):
        repeats = (clock.write_count + stream.write_count - 1) // stream.write_count
        fitted.append(Stream((stream.ids[0], *((stream.ids[1:] * repeats)[:clock.write_count])), clock.ticks))
    return runner.state(tuple(fitted), finish=finish)


def zero_state(real, finish, *, compact):
    if isinstance(real, torch.Tensor):
        return real.new_zeros(real.shape if compact else (finish + 1, *SHAPE))
    return real.empty()


POOLED_CE_MODES = ("real", "delete-other")
HELD_OUT_SPLITS = ("test", "arithmetic-held-out")
EPISODES_PER_BATCH = 4
REQUESTS_PER_FORWARD = 8
CACHED_REQUESTS_PER_FORWARD = 24


def swap_slot(index, job_count):
    return (index + 1) % job_count


def replay(runner, example, streams, donor_streams, output_limit, opposite=None, *, pooled_ce=False, defer=None,
           capture_text=False, demonstrations=None):
    jobs = example.episode.jobs
    finish = runner.finish(streams)
    outcomes = {mode: [] for mode in (*MODES, FEWSHOT_MODE) if mode != FEWSHOT_MODE or demonstrations is not None}
    for i, job in enumerate(jobs):
        other_researchers = {other.researcher for other in jobs if other != job}
        request = streams[job.requester]
        peer_seats = tuple(seat for seat in range(len(streams)) if seat != job.requester)
        peers = tuple(streams[seat] for seat in peer_seats)
        donor = tuple(donor_streams[seat] for seat in peer_seats)
        real = runner.state(peers, finish=finish)
        # Run zero through the interface; private bypasses it.
        states = {
            "real": real,
            "private": None,
            "zero": zero_state(real, finish, compact=False) if defer is None else runner.zero(real, finish),
            "donor": peer_state(runner, donor, peers, finish=finish),
            "delete-own": runner.state(tuple(streams[s] for s in peer_seats if s != job.researcher), finish=finish),
            "delete-other": runner.state(tuple(streams[s] for s in peer_seats if s not in other_researchers),
                                         finish=finish),
            "singleton": runner.state((streams[job.researcher],), finish=finish),
        }
        text = text_replays(runner.tokenizer, example, streams, job, finish)
        for mode in outcomes:
            visible, deadline = request, finish
            if mode == "swap":
                if opposite is None:
                    outcomes[mode].append({"exact": None, "swapped_exact": None})
                    continue
                alternate, alt_streams = opposite
                slot = swap_slot(i, len(jobs))
                alt_job = alternate.episode.jobs[slot]
                visible = alt_streams[alt_job.requester]
                deadline = runner.finish(alt_streams)
                state = runner.state(tuple(stream for seat, stream in enumerate(alt_streams)
                                           if seat != alt_job.requester), finish=deadline)
            elif mode in text:
                visible, deadline, state = text[mode]
            elif mode == FEWSHOT_MODE:
                visible, deadline, state = fewshot_request(runner.tokenizer, example, job, demonstrations)
            else:
                state = states[mode]
            deadline = max(deadline, visible.ticks[-1] + 1)
            replay_request = (visible, deadline, state)
            fixture = example.fixtures[i]
            swap_fixture = alternate.fixtures[slot] if mode == "swap" else None
            target = job.answer if pooled_ce and mode in POOLED_CE_MODES else None
            raw = capture_text and mode in (*TEXT_MODES, FEWSHOT_MODE)
            first_line = mode == FEWSHOT_MODE
            if defer is None:
                answer = runner.decode(visible, finish=deadline, state=state, output_limit=output_limit)
                row = score_replay(runner, replay_request, answer, fixture, swap_fixture, target, output_limit, raw,
                                   first_line=first_line)
            else:
                row = {}
                defer.append((row, replay_request, fixture, swap_fixture, target, raw, first_line))
            outcomes[mode].append(row)
    return outcomes


def score_replay(runner, request, answer, fixture, swap_fixture, target, output_limit, raw, *, first_line=False):
    submission = answer.partition("\n")[0] if first_line else answer
    row = {"exact": int(score(submission, fixture)["pass"])}
    if raw:
        row["generation"] = answer
    if swap_fixture is not None:
        row["swapped_exact"] = int(score(answer, swap_fixture)["pass"])
    if target is not None:
        visible, deadline, state = request
        ce, tokens = runner.answer_token_ce(visible, target, finish=deadline, state=state, output_limit=output_limit)
        row.update(answer_ce_sum=float(ce), answer_tokens=tokens)
    return row


def batches(rows, size):
    rows = iter(rows)
    while chunk := list(islice(rows, size)):
        yield chunk


def evaluate_text(runner, examples, *, update, seed, output_limit, check_stop):
    def entries():
        for example in examples:
            streams = example.streams(runner.tokenizer, seed, "realistic")
            finish = runner.finish(streams)
            for job, fixture in zip(example.episode.jobs, example.fixtures, strict=True):
                yield example.episode.block_id, job.requester, fixture, text_replays(
                    runner.tokenizer, example, streams, job, finish)

    rows = []
    for batch in batches(entries(), REQUESTS_PER_FORWARD):
        check_stop()
        answers = {mode: runner.decode_batch([entry[3][mode] for entry in batch], output_limit=output_limit)
                   for mode in TEXT_MODES}
        for i, (block, requester, fixture, _) in enumerate(batch):
            rows.append({"block_id": block, "requester": requester, "scores": {
                mode: {"generation": output[i], "exact": int(score(output[i], fixture)["pass"])}
                for mode, output in answers.items()}})
    return {"kind": "c8_text_comparison", "bank": "c8", "step": update, "requests": len(rows),
            "hits": {mode: sum(row["scores"][mode]["exact"] for row in rows) for mode in TEXT_MODES},
            "item_outcomes": rows}


class ReplayCache:
    def __init__(self, runner):
        self.runner = runner
        self.tokenizer = runner.tokenizer
        self.states = {}
        self.writes = {}
        self.zeros = {}

    def finish(self, streams):
        return self.runner.finish(streams)

    def state(self, streams, *, finish):
        key = (streams, finish)
        if key not in self.states:
            self.states[key] = self.runner.state(streams, finish=finish, writer_cache=self.writes)
        return self.states[key]

    def zero(self, real, finish):
        if finish not in self.zeros:
            self.zeros[finish] = zero_state(real, finish, compact=True)
        return self.zeros[finish]


@torch.no_grad()
def evaluate_items(runner, prepared, *, output_limit, held_out, batched, check_stop=None, capture_text=False,
                   cached=False, demonstrations=None, episode_chunk_size=EPISODES_PER_BATCH,
                   cached_forward_size=CACHED_REQUESTS_PER_FORWARD):
    def make_item(entry, cache, defer=None):
        example, streams, donor, opposite = entry
        return {"block_id": example.episode.block_id, "cluster": example.episode.cluster,
                "kind": example.episode.kind, "family": example.family,
                "donor_retimed_tokens": sum(abs(a.write_count - b.write_count)
                                             for a, b in zip(streams, donor, strict=True)),
                "scores": replay(cache, example, streams, donor, output_limit, opposite,
                                 pooled_ce=held_out, defer=defer, capture_text=capture_text,
                                 demonstrations=demonstrations)}

    if not batched:
        return [make_item(entry, runner) for entry in prepared]
    decode = runner.decode_cached_batch if cached else runner.decode_batch
    forward_size = cached_forward_size if cached else REQUESTS_PER_FORWARD
    items = []
    for chunk in batches(prepared, episode_chunk_size):
        if check_stop:
            check_stop()
        cache, deferred = ReplayCache(runner), []
        items.extend(make_item(entry, cache, deferred) for entry in chunk)
        requests = {}
        for _, request, *_ in deferred:
            stream, finish, state = request
            requests.setdefault((stream, finish, id(state)), request)
        answers = {}
        for has_state in (False, True):
            group = [(key, req) for key, req in requests.items() if (req[2] is not None) == has_state]
            group.sort(key=lambda pair: len(pair[1][0].ids))
            for batch in batches(group, forward_size):
                keys, reqs = zip(*batch, strict=True)
                answers.update(zip(keys, decode(reqs, output_limit=output_limit), strict=True))
        for row, request, fixture, swap_fixture, target, raw, first_line in deferred:
            stream, finish, state = request
            row.update(score_replay(runner, request, answers[stream, finish, id(state)], fixture,
                                    swap_fixture, target, output_limit, raw, first_line=first_line))
    return items


def donor_for(example, streams, candidates):
    # Match the seat loads without importing provenance or task labels into model input.
    matches = [(sum(abs(len(a.ids) - len(b.ids)) for a, b in zip(streams, other, strict=True)), other)
               for donor, other in candidates
               if donor.episode.cluster != example.episode.cluster
               and not set(donor.episode.source_ids).intersection(example.episode.source_ids)]
    if not matches:
        raise ValueError("no unrelated donor")
    return min(matches, key=lambda item: item[0])[1]


def matched_opposite(example, candidates):
    def assignment(episode, job):
        scope, _, excerpt = episode.agent_texts[job.requester].partition("\n\n")
        _, _, evidence = episode.agent_texts[job.researcher].partition("\n\n")
        return scope, excerpt, evidence

    for alternate in candidates:
        if len(alternate.episode.jobs) != len(example.episode.jobs):
            continue
        if any(score(old.answer, fixture)["pass"] or score(new.answer, old_fixture)["pass"]
               for old, old_fixture in zip(example.episode.jobs, example.fixtures, strict=True)
               for new, fixture in zip(alternate.episode.jobs, alternate.fixtures, strict=True)):
            continue
        original, reassigned = example.episode, alternate.episode
        if all(all(before != after for before, after in zip(
                assignment(original, old), assignment(reassigned, reassigned.jobs[swap_slot(i, len(original.jobs))]),
                strict=True)) for i, old in enumerate(original.jobs)):
            return alternate
    return None


@torch.no_grad()
def evaluate(runner, examples, *, donors, split, update, seed, output_limit, swap_pool=None,
             batched=False, dispatch=None, check_stop=None, cached=False, demonstrations=None, **batch_options):
    def prepared(rows):
        for ex in rows:
            yield ex, ex.streams(runner.tokenizer, seed, "realistic")

    candidates = list(prepared(donors))
    examples = list(examples)
    by_block = defaultdict(list)
    for ex in examples if swap_pool is None else swap_pool:
        by_block[(ex.episode.block_id, ex.episode.kind)].append(ex)
    held_out = split in HELD_OUT_SPLITS

    def replay_inputs():
        for example, streams in prepared(examples):
            donor = donor_for(example, streams, candidates)
            swap = matched_opposite(example, by_block[(example.episode.block_id, example.episode.kind)])
            opposite = (swap, swap.streams(runner.tokenizer, seed, "realistic")) if swap else None
            yield example, streams, donor, opposite

    options = batch_options
    if demonstrations is not None:
        options["demonstrations"] = demonstrations
    if dispatch is None:
        items = evaluate_items(runner, replay_inputs(), output_limit=output_limit, held_out=held_out,
                               batched=batched, check_stop=check_stop, capture_text=split == "c8", cached=cached,
                               **options)
    else:
        items = dispatch(replay_inputs(), output_limit=output_limit, held_out=held_out, batched=batched,
                         capture_text=split == "c8", **({"cached": True} if cached else {}), **options)
    if not items:
        raise ValueError(f"empty {split} evaluation")
    fits = {}
    for mode in items[0]["scores"]:
        rows = [item["scores"][mode] for item in items if item["scores"][mode][0]["exact"] is not None]
        job_total = sum(map(len, rows))
        joint = sum(all(job["exact"] for job in row) for row in rows) / len(rows) if rows else None
        fits[mode] = {
            "remote": sum(job["exact"] for row in rows for job in row) / job_total if rows else None,
            "both_correct" if len(items[0]["scores"][mode]) == 2 else "all_correct": joint,
        }
        if mode == "swap":
            fits[mode].update(paired_episodes=len(rows), swapped_remote=(
                sum(job["swapped_exact"] for row in rows for job in row) / job_total if rows else None))
        if held_out and mode in POOLED_CE_MODES:
            tokens = sum(job["answer_tokens"] for row in rows for job in row)
            fits[mode]["pooled_answer_ce"] = sum(job["answer_ce_sum"] for row in rows for job in row) / tokens
            fits[mode]["answer_tokens"] = tokens
    remote_delta = fits["real"]["remote"] - max(fits["zero"]["remote"], fits["donor"]["remote"])
    if "all_correct" in fits["real"]:
        accuracy = {
            mode: [sum(job["exact"] for job in rows) / len(items)
                   for rows in zip(*(item["scores"][mode] for item in items), strict=True)]
            for mode in ("real", "zero", "donor")
        }
        fits["real"]["per_job_remote_margin"] = [
            real - max(zero, donor) for real, zero, donor in zip(
                accuracy["real"], accuracy["zero"], accuracy["donor"], strict=True)]
    return {"kind": "final_eval" if held_out else "evaluation",
            "split": split, "bank": split, "update": update, "step": update, "seed": seed, "fits": fits,
            "remote_real_minus_stronger_control": remote_delta, "item_outcomes": items}
