"""Causal HYBRID execution for paired four-agent passage episodes."""

import gc
import math
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache, masking_utils

from shared_board.p4_decode_ffn_graphs import DecodeFFNGraphs
from shared_board.p4_decode_qkv_graphs import DecodeQKVGraphs
from shared_board.p4_decode_read_graphs import DecodeReadGraphs
from shared_board.p4_decode_graphs import DecodeNormGraphs
from shared_board.p4_decode_timing import decode_span, resolve_decode_readback


SHAPE = (32, 1024)
DEPTHS = (0, 7, 14)
LANDINGS = (*map(str, DEPTHS), "post")
VALUE_WIDTH = 128
PACK_WIDTH = SHAPE[0] + VALUE_WIDTH


def merge_caches(caches):
    """Concatenate equal-length key/value caches along the batch axis."""
    first = caches[0]
    for layer, *rest in zip(first.layers, *(cache.layers for cache in caches[1:]), strict=True):
        if rest:
            layer.keys = torch.cat([layer.keys, *(part.keys for part in rest)])
            layer.values = torch.cat([layer.values, *(part.values for part in rest)])
    return first


# --wide-eval-decode: a token step whose batch has ended checks this often, one host sync per check.
EARLY_STOP_EVERY = 4

_THREAD_VALUES = threading.local()
_PADDING_LOCK = threading.Lock()
_COUNT_LOCK = threading.Lock()


class PerThread:
    """An attribute each thread sets and reads on its own, so two threads can each run one forward through the
    same host and its hooks. Kept off the instance, so the module still deep-copies and pickles."""

    def __init__(self, default=None):
        self.default = default

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return getattr(_THREAD_VALUES, "values", {}).get((id(obj), self.name), self.default)

    def __set__(self, obj, value):
        values = _THREAD_VALUES.__dict__.setdefault("values", {})
        if value is self.default:
            values.pop((id(obj), self.name), None)
        else:
            values[id(obj), self.name] = value


class HostPadding:
    """Hand transformers' SDPA mask-skip test a CPU copy of the 2D padding mask, so it reads no CUDA tensor back.

    `_ignore_causal_mask_sdpa` asks `padding_mask.all()` (or its sum) on the device, one stream sync per forward. The
    decoder builds the same mask on the host, so the test sees the same values and makes the same choice: same mask,
    same kernels. Any argument shape it was not given a copy for goes to transformers unchanged. The first copy used is
    compared with the device mask (one sync per runner), and any difference turns the copy off.
    """

    mask = PerThread()

    def __init__(self):
        self.mask, self.trusted, self.verified, self.verify_every = None, True, False, False
        self.depth = 0

    def __enter__(self):
        with _PADDING_LOCK:
            if not self.depth:
                self.original = masking_utils._ignore_causal_mask_sdpa
                masking_utils._ignore_causal_mask_sdpa = self.ignore
            self.depth += 1
        return self

    def __exit__(self, *_):
        with _PADDING_LOCK:
            self.depth -= 1
            if not self.depth:
                masking_utils._ignore_causal_mask_sdpa = self.original
        self.mask = None

    def ignore(self, *args, **kwargs):
        mask = self.mask
        if (self.trusted and mask is not None and args and isinstance(args[0], torch.Tensor)
                and tuple(args[0].shape) == tuple(mask.shape)):
            if self.verify_every or not self.verified:
                self.verified = True
                self.trusted = torch.equal(args[0].to("cpu", torch.bool), mask)
            if self.trusted:
                args = (mask, *args[1:])
        return self.original(*args, **kwargs)


@dataclass(frozen=True)
class Stream:
    ids: tuple[int, ...]
    ticks: tuple[int, ...]

    def tokens(self):
        return tuple(zip(self.ids, self.ticks, strict=True))

    @property
    def write_count(self):
        return len(self.ids) - 1


def scope_control(episode):
    """Replace only the framing; retain the source excerpts, seat layout and answers."""
    texts = list(episode.agent_texts)
    for job in episode.jobs:
        _, _, evidence = texts[job.researcher].partition("\n\n")
        name = evidence.splitlines()[0]
        _, _, excerpts = texts[job.requester].partition("\n\n")
        texts[job.requester] = (f"Where was {name} born? Give only the birthplace. "
                                f"Here are the excerpts under review.\n\n{excerpts}")
        texts[job.researcher] = f"Research on {name}: check the biographical source below.\n\n{evidence}"
    return tuple(texts)


def paired_streams(realistic, independent, tokenizer, seed):
    """Align original source tokens; extend shorter streams with their own source text."""
    rng = random.Random(seed)
    result = [[], []]
    for pair in zip(realistic, independent, strict=True):
        parts = [[tuple(tokenizer.encode(part, add_special_tokens=False)) for part in
                  (head, separator + evidence)] for head, separator, evidence in
                 (text.partition("\n\n") for text in pair)]
        if parts[0][1:] != parts[1][1:]:
            raise ValueError("the control changed the evidence")
        offset = rng.randrange(8)
        width = max(len(head) for head, _ in parts)
        for arm, (header, suffix) in enumerate(parts):
            gap = width - len(header)
            if gap and not suffix:
                raise ValueError("no local source text to match the framing budget")
            filler = (suffix * ((gap + len(suffix) - 1) // len(suffix)))[:gap] if gap else ()
            ids = (tokenizer.bos_token_id, *header, *filler, *suffix)
            result[arm].append(Stream(ids, tuple(range(offset, offset + len(ids)))))
    return tuple(map(tuple, result))


class Projection(nn.Module):
    def __init__(self, source, width, *, bias=True, zero=False, start=None):
        super().__init__()
        self.base = nn.Linear(source, width, bias=bias)
        if zero or start is not None:
            nn.init.zeros_(self.base.weight)
        if start is not None:
            nn.init.constant_(self.base.bias, math.log(start / (1 - start)))
        self.branches = nn.ModuleList(deepcopy(self.base) for _ in range(3))
        for parameter in self.branches.parameters():
            nn.init.zeros_(parameter)

    def forward(self, value):
        a, b, c = (branch(value) for branch in self.branches)
        return self.base(value) + F.silu(a) + b.tanh() + F.softsign(c)


def causal_state(ticks, keys, gates, values, length, *, compact=False):
    keys, gates, values = keys.double(), gates.double(), values.double()
    writes = (keys * gates[..., None]).unsqueeze(-1) * torch.cat((keys, values), -1).unsqueeze(-2)
    writes = writes.permute(1, 2, 0, 3).flatten(2)
    moments = writes.new_zeros(length, SHAPE[0], writes.shape[-1]).index_add(0, ticks + 1, writes)
    state = moments.cumsum(0)
    return state if compact else F.pad(state, (0, SHAPE[1] - writes.shape[-1]))


class LexicalBinding(nn.Module):
    DIM = 48

    def __init__(self, seed):
        super().__init__()
        d = self.DIM
        rng = torch.Generator().manual_seed(seed)
        rotations = torch.linalg.qr(torch.randn(2, d, d, generator=rng, dtype=torch.float64)).Q
        self.register_buffer("rotations", rotations.float(), persistent=False)
        self.register_buffer("projection", torch.randn(4 * d, 256, generator=rng) / math.sqrt(256),
                             persistent=False)

    def lift(self, bound):
        left, right = self.rotations
        interaction = F.normalize((bound @ left) * (bound @ right), dim=-1)
        return F.normalize(torch.cat((bound, interaction), -1), dim=-1)

    def forward(self, tokens, valid):
        d = self.DIM
        tokens = F.normalize(tokens.float(), dim=-1)
        previous = F.pad(tokens, (0, 0, 1, 0))[..., :-1, :]
        earlier = F.pad(previous, (0, 0, 1, 0))[..., :-1, :]
        previous_valid = F.pad(valid, (1, 0))[..., :-1]
        earlier_valid = F.pad(previous_valid, (1, 0))[..., :-1]
        pair_valid = valid & previous_valid
        triple_valid = pair_valid & earlier_valid

        y = tokens.roll(1, -1)
        pair = previous + y + math.sqrt(d) * previous * y
        y, z = previous.roll(1, -1), tokens.roll(2, -1)
        p = F.normalize(earlier + y + math.sqrt(d) * earlier * y, dim=-1)
        triple = p + .7 * z + .7 * math.sqrt(d) * y * z
        pair = self.lift(F.normalize(pair, dim=-1)) * pair_valid[..., None]
        triple = self.lift(F.normalize(triple, dim=-1)) * triple_valid[..., None]
        return torch.cat((pair, triple), -1) @ self.projection


DEFAULT_READ_LIMITER_TAU = 2.0
SMOOTH_LIMITER_FORMULA = "v / sqrt(mean(v^2) + tau^2)"


def smooth_amplitude_limit(value: torch.Tensor, tau: float = DEFAULT_READ_LIMITER_TAU) -> torch.Tensor:
    """Smoothly limit retrieved RMS amplitude without amplifying weak reads to unit RMS."""
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("limiter_tau must be finite and positive")
    v = value.float()
    return v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + tau * tau)


class P4Runner(nn.Module):
    # Per-forward hook state: what the next host forward captures and reads, per thread.
    capture = PerThread()
    delivery = PerThread()
    delivery_is_table = PerThread(False)
    query_cue = PerThread()

    def __init__(self, host, tokenizer, *, read_floor, write_gate_start, feature_seed=12301,
                 pheromone_ridge=False, vsa_ngram_keys=False,
                 limiter_tau: float | None = DEFAULT_READ_LIMITER_TAU):
        super().__init__()
        if limiter_tau is not None and (not math.isfinite(limiter_tau) or limiter_tau <= 0.0):
            raise ValueError("limiter_tau must be finite and positive or None")
        self.base = host.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        width = host.config.hidden_size
        if width < VALUE_WIDTH or host.config.num_hidden_layers <= DEPTHS[-1]:
            raise ValueError("host cannot accommodate the P4 read/write depths")
        self.floor = read_floor
        self.limiter_tau = None if limiter_tau is None else float(limiter_tau)
        self.pheromone_ridge = pheromone_ridge
        self.binding = LexicalBinding(feature_seed) if vsa_ngram_keys else None
        self.write_keys = nn.ModuleList(Projection(width, 256, bias=False) for _ in DEPTHS)
        self.write_gates = nn.ModuleList(Projection(width, 1, start=write_gate_start) for _ in DEPTHS)
        self.residuals = nn.ModuleList(Projection(width, VALUE_WIDTH, bias=False, zero=True) for _ in DEPTHS)
        self.read_keys = nn.ModuleDict({name: Projection(width, 256, bias=False) for name in LANDINGS[1:]})
        self.read_gates = nn.ModuleDict({name: Projection(width, 1) for name in LANDINGS})
        self.match_gates = nn.ModuleDict({name: Projection(VALUE_WIDTH, 1, bias=False, zero=True)
                                         for name in LANDINGS})
        self.register_buffer("omega", torch.stack([
            torch.randn(256, SHAPE[0] // 2, generator=torch.Generator().manual_seed(feature_seed + d)) / 8
            for d in DEPTHS
        ]), persistent=False)
        self.capture = self.delivery = None
        self.delivery_is_table = False
        for i, depth in enumerate(DEPTHS):
            self.host.model.layers[depth].register_forward_pre_hook(self.layer_hook(i), with_kwargs=True)
        self.host.model.norm.register_forward_hook(self.post_hook)

    @property
    def host(self):
        return self.base

    def layer_hook(self, depth):
        def hook(_layer, args, kwargs):
            if self.capture is not None:
                self.capture[depth] = args[0] if args else kwargs["hidden_states"]
            if self.delivery is not None:
                name = LANDINGS[depth]
                if args:
                    return (self.read(args[0], name, depth), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": self.read(kwargs["hidden_states"], name, depth)}
        return hook

    def post_hook(self, _layer, _args, hidden):
        if self.delivery is not None:
            return self.read(hidden, "post", len(DEPTHS) - 1)

    def lexical_cue(self, ids, valid=None):
        if self.binding is None:
            return None
        if valid is None:
            valid = torch.ones_like(ids, dtype=torch.bool)
        tokens = self.host.get_input_embeddings()(ids)[..., :self.binding.DIM]
        return self.binding(tokens, valid)

    def query_forward(self, forward, ids, valid=None, *, lexical_history=None, **kwargs):
        if self.binding is None or self.delivery is None:
            return forward(input_ids=ids, **kwargs)
        if lexical_history is None:
            cue = self.lexical_cue(ids, valid)
        else:
            history_ids, history_valid = lexical_history
            cue = self.lexical_cue(torch.cat((history_ids, ids), -1), torch.cat((history_valid, valid), -1))
            cue = cue[..., -ids.shape[-1]:, :]
        self.query_cue = cue
        try:
            return forward(input_ids=ids, **kwargs)
        finally:
            self.query_cue = None

    def address(self, raw, project, cue=None):
        address = project(F.rms_norm(raw.float(), raw.shape[-1:]))
        return address if cue is None else address + cue

    def features(self, raw, depth, project, cue=None):
        angles = self.address(raw, project, cue) @ self.omega[depth]
        return torch.cat((angles.cos(), angles.sin()), -1) / math.sqrt(self.omega.shape[-1])

    @staticmethod
    def solve_write_table(state, *, pheromone_ridge=False):
        gram, moment = state.split((SHAPE[0], VALUE_WIDTH), dim=-1)
        gram, moment = gram.double(), moment.double()
        floor = 1e-3 if pheromone_ridge else 1e-12
        ridge = 1e-4 * (gram.diagonal(dim1=-2, dim2=-1).sum(-1) / SHAPE[0]).clamp_min(floor)
        eye = torch.eye(SHAPE[0], device=state.device, dtype=gram.dtype)
        return torch.linalg.solve_ex(gram + ridge[..., None, None] * eye, moment)[0]

    def read(self, hidden, name, depth):
        table = (self.delivery[..., depth * VALUE_WIDTH:(depth + 1) * VALUE_WIDTH]
                 if self.delivery_is_table else self.solve_write_table(
                     self.delivery[..., depth * PACK_WIDTH:(depth + 1) * PACK_WIDTH],
                     pheromone_ridge=self.pheromone_ridge))
        project = self.write_keys[0] if name == "0" else self.read_keys[name]
        key = self.features(hidden, depth, project, self.query_cue)
        value = (key.double().unsqueeze(-2) @ table).squeeze(-2).float()
        bound = torch.linalg.matrix_norm(table).unsqueeze(-1).float()
        return self.inject(hidden, name, value, bound)

    def inject(self, hidden, name, value, bound):
        match = value.abs() * math.sqrt(VALUE_WIDTH) / (bound + 1e-6)
        norm = lambda tensor: F.rms_norm(tensor, tensor.shape[-1:], eps=1e-6)
        strength = self.floor + (1 - self.floor) * (
            self.read_gates[name](norm(hidden.float())) + self.match_gates[name](match)).sigmoid()
        scale = 1.4826 * hidden.detach().float().abs().median(-1, keepdim=True).values
        limited = norm(value) if self.limiter_tau is None else smooth_amplitude_limit(value, self.limiter_tau)
        return hidden + F.pad(strength * limited * scale, (0, hidden.shape[-1] - VALUE_WIDTH)).to(hidden.dtype)

    def writer_values(self, tokens):
        with decode_span("writer_input_h2d"):
            ids = self.omega.new_tensor(tokens, dtype=torch.long)
        with torch.no_grad():
            self.capture = {}
            try:
                with decode_span("writer_forward"):
                    final = self.host.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, 1:]
                hidden = [self.capture[i][0, :-1] for i in range(len(DEPTHS))]
            finally:
                self.capture = None
            frozen = self.host.get_input_embeddings()(ids[1:])[..., :VALUE_WIDTH].float()
        final = F.rms_norm(final.float(), final.shape[-1:], eps=1e-6)
        cue = self.lexical_cue(ids[:-1])
        return (torch.stack([self.features(h, i, self.write_keys[i], cue) for i, h in enumerate(hidden)]),
                torch.stack([gate(final).sigmoid().squeeze(-1) for gate in self.write_gates]),
                torch.stack([frozen + model(final) for model in self.residuals]))

    def state(self, streams, *, finish, writer_cache=None):
        ticks, raw_keys, raw_gates, raw_values = [], [], [], []
        for stream in streams:
            tokens = stream.ids
            if writer_cache is None:
                keys, gates, values = self.writer_values(tokens)
            else:
                keys, gates, values = self.cached_writes(tokens, writer_cache)
            ticks.extend(stream.ticks[1:])
            raw_keys.append(keys)
            raw_gates.append(gates)
            raw_values.append(values)
        ticks = self.omega.new_tensor(ticks, dtype=torch.long)
        keys, gates, values = (torch.cat(items, dim=1) for items in (raw_keys, raw_gates, raw_values))
        return causal_state(ticks, keys, gates, values, finish + 1, compact=writer_cache is not None)

    def logits(self, ids, ticks, state=None):
        tokens = self.omega.new_tensor(ids, dtype=torch.long)[None]
        self.delivery = None if state is None else state[list(ticks)][None]
        try:
            return self.query_forward(self.host, tokens, use_cache=False).logits[0].float()
        finally:
            self.delivery = None

    @staticmethod
    def finish(streams):
        return max(stream.ticks[-1] for stream in streams) + 1

    def answer_token_ce(self, stream, answer, *, finish, state, output_limit, reduction="sum"):
        target = (*self.tokenizer.encode(answer, add_special_tokens=False), self.tokenizer.eos_token_id)
        if len(target) > output_limit:
            raise ValueError("answer exceeds the registered output limit")
        prefix, ticks = zip(*stream.tokens(), strict=True)
        ticks = (*ticks[:-1], *((finish,) * len(target)))
        logits = self.logits((*prefix, *target[:-1]), ticks, state)
        loss = F.cross_entropy(logits[-len(target):], logits.new_tensor(target, dtype=torch.long),
                               reduction=reduction)
        return loss, len(target)

    def answer_loss(self, streams, jobs, *, output_limit):
        finish = self.finish(streams)
        losses = []
        for job in jobs:
            stream = streams[job.requester]
            state = self.state(tuple(peer for i, peer in enumerate(streams) if i != job.requester), finish=finish)
            loss, _ = self.answer_token_ce(stream, job.answer, finish=finish, state=state,
                                           output_limit=output_limit, reduction="mean")
            losses.append(loss)
        return torch.stack(losses).mean()

    def to_device(self, tensor):
        return tensor.to(self.omega.device)

    def batch_writer_values(self, streams):
        device = self.omega.device
        inputs = [torch.tensor(stream.ids) for stream in streams]
        lengths = self.to_device(torch.tensor([len(ids) for ids in inputs]))
        ids = self.to_device(nn.utils.rnn.pad_sequence(inputs, batch_first=True))
        positions = torch.arange(ids.shape[1], device=device)
        self.capture = {}
        try:
            with torch.no_grad():
                last = self.host.model(input_ids=ids, attention_mask=positions < lengths[:, None],
                                       use_cache=False).last_hidden_state[:, 1:]
                hidden = [self.capture[i][:, :-1] for i in range(len(DEPTHS))]
                frozen = self.host.get_input_embeddings()(ids[:, 1:])[..., :VALUE_WIDTH].float()
        finally:
            self.capture = None
        last = F.rms_norm(last.float(), (last.shape[-1],), eps=1e-6)
        cue = self.lexical_cue(ids[:, :-1], positions[1:] < lengths[:, None])
        key = torch.stack([self.features(h, i, self.write_keys[i], cue) for i, h in enumerate(hidden)], dim=2)
        gate = torch.stack([p(last).sigmoid() for p in self.write_gates], dim=2)
        value = torch.stack([frozen + p(last) for p in self.residuals], dim=2)
        return key, gate, value

    def batch_loss(self, examples, *, output_limit):
        device = self.omega.device
        batch = len(examples)
        seats = len(examples[0][0])
        job_count = len(examples[0][1])
        if not job_count or any(len(group) != seats or len(jobs) != job_count for group, jobs in examples):
            raise ValueError("a batch must have uniform nonempty job and seat counts")
        streams = [stream for group, _ in examples for stream in group]
        key, gate, value = (part.double() for part in self.batch_writer_values(streams))
        outer = (key * gate).unsqueeze(-1) * torch.cat((key, value), -1).unsqueeze(-2)
        by_token = F.pad(outer.cumsum(dim=1), (0, 0, 0, 0, 0, 0, 1, 0))
        by_token = by_token.reshape(batch, seats, *by_token.shape[1:])
        starts = torch.tensor([s.ticks[0] for s in streams], device=device).reshape(batch, seats)
        lengths = torch.tensor([len(stream.ids) for stream in streams], device=device).reshape(batch, seats)
        requests, tick_rows, target_rows, answer_positions, requesters = [], [], [], [], []
        for group, jobs in examples:
            for job in jobs:
                stream = group[job.requester]
                target = (*self.tokenizer.encode(job.answer, add_special_tokens=False), self.tokenizer.eos_token_id)
                if len(target) > output_limit:
                    raise ValueError("answer exceeds the registered output limit")
                requests.append(torch.tensor((*stream.ids, *target[:-1])))
                tick_rows.append(torch.tensor((*stream.ticks[:-1], *((self.finish(group),) * len(target)))))
                target_rows.append(torch.tensor(target))
                answer_positions.append(torch.arange(len(stream.ids) - 1, len(stream.ids) - 1 + len(target)))
                requesters.append(job.requester)
        ticks = nn.utils.rnn.pad_sequence(tick_rows, batch_first=True).to(device).reshape(batch, job_count, -1)
        index = (ticks[:, :, None, :] - starts[:, None, :, None] - 1).clamp_min(0)
        index = torch.minimum(index, lengths[:, None, :, None] - 1)
        owner = torch.tensor(requesters, device=device).reshape(batch, job_count)
        seat = torch.arange(seats, device=device)
        keep = (seat != owner[..., None]).nonzero(as_tuple=True)
        current = by_token[keep[0][:, None], keep[2][:, None], index[keep]]
        merged = current.reshape(batch, job_count, seats - 1, *current.shape[1:]).sum(dim=2)
        merged = merged.flatten(0, 1).transpose(-3, -2).flatten(-2)
        return self.batch_answer_loss(requests, target_rows, answer_positions, merged)

    def batch_answer_loss(self, requests, target_rows, answer_positions, delivery):
        device = self.omega.device
        queries = self.to_device(nn.utils.rnn.pad_sequence(requests, batch_first=True))
        mask = torch.arange(queries.shape[1], device=device) < self.to_device(torch.tensor(
            [len(row) for row in requests]))[:, None]
        self.delivery = delivery
        try:
            features = self.query_forward(self.host.model, queries, mask, attention_mask=mask,
                                          use_cache=False).last_hidden_state
        finally:
            self.delivery = None
        rows = torch.arange(len(requests), device=device).repeat_interleave(
            self.to_device(torch.tensor([len(row) for row in target_rows])))
        selected = features[rows, self.to_device(torch.cat(answer_positions))]
        logits = self.host.lm_head(selected).float()
        cap = getattr(self.host.config, "final_logit_softcapping", None)
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        losses = F.cross_entropy(logits, self.to_device(torch.cat(target_rows)), reduction="none")
        counts = self.to_device(torch.tensor([len(row) for row in target_rows]))
        return (losses / counts[rows]).sum() / len(requests)

    @torch.no_grad()
    def decode(self, stream, *, finish, state, output_limit):
        prefix, times = zip(*stream.tokens(), strict=True)
        answers = []
        for _ in range(output_limit):
            logits = self.logits((*prefix, *answers), (*times[:-1], *((finish,) * (len(answers) + 1))), state)
            token = int(logits[-1].argmax())
            if token == self.tokenizer.eos_token_id:
                break
            answers.append(token)
        return self.tokenizer.decode(answers, skip_special_tokens=True)

    def decode_tables(self, requests):
        tables = {}
        for stream, finish, state in requests:
            if state is None:
                continue
            ticks = (*stream.ticks[:-1], finish)
            key = (id(state), ticks)
            if key not in tables:
                visible = state[list(ticks)]
                tables[key] = torch.cat([self.solve_write_table(part, pheromone_ridge=self.pheromone_ridge)
                                         for part in visible[..., :len(DEPTHS) * PACK_WIDTH].split(PACK_WIDTH, dim=-1)],
                                        dim=-1)
        return [tables[(id(state), (*stream.ticks[:-1], finish))]
                for stream, finish, state in requests if state is not None]

    def cached_deliveries(self, tables, width):
        return (torch.stack([F.pad(table, (0, 0, 0, 0, width - len(table), 0)) for table in tables]),
                torch.stack([table[-1:] for table in tables]))

    def recompute_delivery(self, tables, active, length):
        return torch.stack([torch.cat((table, table[-1:].expand(length - len(table), -1, -1)))
                            for i in active for table in (tables[i],)])

    wide_eval_prefill = None
    overlap_eval_tables = False
    overlap_eval_writer = False
    eval_memory_cap = None
    writer_next = None
    writer_future = None
    writer_pool = None
    writer_ready = None
    writer_token_bytes = None
    wide_decode_exact = None
    wide_decode_oom = False
    wide_decode_checked = frozenset()
    decode_counts = None
    sliding_windows = None
    wide_eval_half = None
    decode_streams = None
    concurrent_eval_decode = False
    eval_streams = None
    decode_trace = PerThread()
    host_padding_decode = False
    cuda_graph_decode_norms = False
    decode_norm_graphs = None
    cuda_graph_decode_ffn = False
    decode_ffn_graphs = None
    cuda_graph_decode_qkv = False
    decode_qkv_graphs = None
    cuda_graph_decode_read = False
    decode_read_graphs = None
    decode_token_observer = None

    def fresh_cache(self, device):
        """The empty cache the host would build, with each sliding layer's window size already on `device`.

        transformers 5.x's sliding layers move a host `torch.tensor(window)` to the device on first use, one pageable
        copy (a host block) per sliding layer per prefill. Handing them the same value already there skips the copy.
        """
        cache = DynamicCache(config=self.host.model.config)
        if self.sliding_windows is None:
            self.sliding_windows = {}
        for layer in getattr(cache, "layers", ()):
            window = getattr(layer, "_sliding_window_tensor", None)
            if isinstance(window, torch.Tensor):
                key = (int(window), device)
                if key not in self.sliding_windows:
                    self.sliding_windows[key] = window.to(device)
                layer._sliding_window_tensor = self.sliding_windows[key]
        return cache

    def count_decode(self, **counts):
        """Per-eval counts the fit logs as an eval_decode row (cleared after each eval)."""
        with _COUNT_LOCK:
            if self.decode_counts is None:
                self.decode_counts = Counter()
            self.decode_counts.update(counts)

    def cached_writes(self, tokens, writer_cache):
        """Writer outputs for `tokens`, once per eval chunk; under --overlap-eval-writer, the read-ahead's if it has
        them. Either way they come from `writer_values(tokens)`, so they are the same tensors."""
        if tokens not in writer_cache:
            writes = self.prefetched_writes(tokens)
            writer_cache[tokens] = self.writer_values(tokens) if writes is None else writes
            if self.writer_token_bytes is None and len(tokens) > 1:
                size = sum(part.numel() * part.element_size() for part in writer_cache[tokens])
                self.writer_token_bytes = size / (len(tokens) - 1)
        return writer_cache[tokens]

    def read_ahead(self, entries, size):
        """--overlap-eval-writer: yields the eval's replay entries unchanged, one `size` chunk ahead, so the next
        chunk's writer forwards can run on a worker thread while this chunk decodes."""
        entries = iter(entries)
        current = list(islice(entries, size))
        while current:
            upcoming = list(islice(entries, size))
            self.writer_next = tuple(dict.fromkeys(
                stream.ids for _, streams, donor, opposite in upcoming
                for group in (streams, donor, opposite[1] if opposite else ()) for stream in group))
            yield from current
            current = upcoming
        self.writer_next = None

    def start_writer_prefetch(self):
        tokens, self.writer_next = self.writer_next, None
        if not tokens or self.writer_future is not None:
            return
        if self.eval_memory_cap is not None:
            # Only memory the eval has never reserved, at most half of it: the read-ahead holds one chunk's writes.
            need = 2 * (self.writer_token_bytes or math.inf) * sum(len(ids) - 1 for ids in tokens)
            if self.eval_memory_cap - torch.cuda.memory_reserved(self.omega.device) < need:
                self.count_decode(writer_prefetch_skipped=1)
                return
        self.writer_ready = None
        if self.writer_pool is None:
            self.writer_pool = ThreadPoolExecutor(1)
        self.writer_future = self.writer_pool.submit(self.prefetch_writes, tokens)

    def prefetch_writes(self, tokens):
        ready = {}
        try:
            with torch.no_grad():
                for ids in tokens:
                    ready[ids] = self.writer_values(ids)
        except torch.OutOfMemoryError:
            return {}, True
        return ready, False

    def prefetched_writes(self, tokens):
        if self.writer_future is not None:
            future, self.writer_future = self.writer_future, None
            self.writer_ready, oom = future.result()
            self.count_decode(writer_prefetched=len(self.writer_ready), writer_prefetch_oom=int(oom))
            if oom:
                self.overlap_eval_writer = False
        writes = self.writer_ready.pop(tokens, None) if self.writer_ready else None
        if writes is not None:
            self.count_decode(writer_prefetch_used=1)
        return writes

    def end_writer_prefetch(self):
        future, pool = self.writer_future, self.writer_pool
        self.writer_future = self.writer_pool = self.writer_ready = self.writer_next = None
        if future is not None:
            future.exception()
        if pool is not None:
            pool.shutdown()

    def drop_writer_prefetch(self):
        """After a decode OOM: frees the read-ahead's writes and turns it off, so the retry runs as without it."""
        future, held = self.writer_future, self.writer_future is not None or bool(self.writer_ready)
        self.writer_future = self.writer_ready = self.writer_next = None
        if future is not None:
            future.exception()
        if held:
            self.overlap_eval_writer = False
            self.count_decode(writer_prefetch_oom=1)
        return held

    def decode_cached_batch(self, requests, *, output_limit, prefill_size=None):
        if self.overlap_eval_writer and self.writer_next:
            self.start_writer_prefetch()
        if prefill_size is None and self.wide_eval_prefill and len(requests) > self.wide_eval_prefill:
            return self.wide_decode(requests, output_limit=output_limit)
        try:
            return self.cached_decode(requests, output_limit=output_limit, prefill_size=prefill_size)
        except torch.OutOfMemoryError:
            if not self.drop_writer_prefetch():
                raise
        torch.cuda.empty_cache()
        return self.cached_decode(requests, output_limit=output_limit, prefill_size=prefill_size)

    def concurrent_items(self, evaluate_items, entries, chunk, *, check_stop=None, **settings):
        """--concurrent-eval-decode: the registered eval, two `chunk`-episode chunks at a time on two threads and CUDA
        streams.

        Each chunk runs `evaluate_items` exactly as the registered eval runs it (same requests, batches, padding and row
        counts), so every kernel keeps its registered shape and only the launching is shared by two threads.
        `check_stop` runs on the calling thread before each chunk. A CUDA OOM in a chunk turns this off: after freeing
        what that chunk held, it and every later chunk run on the calling thread. Items come back in chunk order.
        """
        device = self.omega.device
        cuda = device.type == "cuda"
        if cuda and self.eval_streams is None:
            self.eval_streams = tuple(torch.cuda.Stream(device) for _ in range(2))
        if self.cuda_graph_decode_norms:
            self.prepare_decode_norm_graphs(self.eval_streams if cuda else ())
        if self.cuda_graph_decode_ffn:
            self.prepare_decode_ffn_graphs(self.eval_streams if cuda else ())
        if self.cuda_graph_decode_qkv:
            self.prepare_decode_qkv_graphs(self.eval_streams if cuda else ())
        if self.cuda_graph_decode_read:
            self.prepare_decode_read_graphs(self.eval_streams if cuda else ())
        current = torch.cuda.current_stream(device) if cuda else None
        free = list(range(2))
        lock = threading.Lock()

        @torch.no_grad()
        def run(part):
            with lock:
                slot = free.pop()
            try:
                if not cuda:
                    return evaluate_items(self, part, **settings)
                stream = self.eval_streams[slot]
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    return evaluate_items(self, part, **settings)
            finally:
                with lock:
                    free.append(slot)

        entries, parts, results, futures, failed = iter(entries), [], [], {}, []

        def settle(index):
            future = futures.pop(index)
            error = future.exception()
            if isinstance(error, torch.OutOfMemoryError):
                # The worker's traceback holds that chunk's tensors; drop it so the retry starts from free memory.
                del future, error
                self.concurrent_eval_decode = False
                self.count_decode(concurrent_oom=1)
                failed.append(index)
            elif error is not None:
                raise error
            else:
                results[index] = future.result()
                self.count_decode(concurrent_chunks=1)

        pool = ThreadPoolExecutor(2)
        try:
            while part := list(islice(entries, chunk)):
                index = len(parts)
                parts.append(part)
                results.append(None)
                if check_stop:
                    check_stop()
                if self.concurrent_eval_decode:
                    while len(futures) >= 2:
                        settle(min(futures))
                    if self.concurrent_eval_decode:
                        futures[index] = pool.submit(run, part)
                        continue
                while futures:
                    settle(min(futures))
                if failed:
                    gc.collect()
                    torch.cuda.empty_cache()
                    for retry in failed:
                        results[retry] = evaluate_items(self, parts[retry], **settings)
                    failed.clear()
                results[index] = evaluate_items(self, part, **settings)
            while futures:
                settle(min(futures))
            if failed:
                gc.collect()
                torch.cuda.empty_cache()
                for retry in failed:
                    results[retry] = evaluate_items(self, parts[retry], **settings)
        finally:
            for future in futures.values():
                future.cancel()
            pool.shutdown(wait=True)
            if cuda:
                for stream in self.eval_streams:
                    current.wait_stream(stream)
        return [item for items in results for item in items]

    def wide_decode(self, requests, *, output_limit):
        """--wide-eval-decode: prompts in `wide_eval_prefill` slices, every later token on the whole batch.

        The first batch with and the first without a shared state are also decoded at the slice width; if any token
        differs, that batch and every later one decode at the slice width. Later batches are not checked: prompt
        padding to the batch's widest prompt and the token-step row count change the floats, so a near-tie token can
        still differ from the registered decode there (exact on the checked batches only; p4_wide_parity_probe.py
        --check-every-batch counts it). A CUDA OOM under the allocator cap falls back the same way, after freeing what
        the wide batch held.
        """
        size = self.wide_eval_prefill

        def narrow():
            return [answer for start in range(0, len(requests), size)
                    for answer in self.cached_decode(requests[start:start + size], output_limit=output_limit)]

        if self.wide_decode_exact is False:
            return narrow()
        try:
            answers = self.wide_batch(requests, output_limit=output_limit, prefill_size=size)
        except torch.OutOfMemoryError:
            answers = None
        if answers is None:
            self.wide_decode_exact, self.wide_decode_oom = False, True
            self.drop_writer_prefetch()
            gc.collect()
            torch.cuda.empty_cache()
            return narrow()
        kind = requests[0][2] is None
        if kind not in self.wide_decode_checked:
            self.wide_decode_checked = self.wide_decode_checked | {kind}
            expected = narrow()
            self.wide_decode_exact = self.wide_decode_exact is not False and answers == expected
            return expected
        return answers

    def wide_batch(self, requests, *, output_limit, prefill_size):
        """One wide batch; under --wide-eval-streams, a batch over `wide_eval_half` rows decodes as two halves, each
        on its own thread and CUDA stream, so every GEMM keeps a half's row count and two threads launch kernels."""
        if not self.wide_eval_half or len(requests) <= self.wide_eval_half:
            return self.cached_decode(requests, output_limit=output_limit, prefill_size=prefill_size)
        middle = -(-len(requests) // 2)
        halves = (requests[:middle], requests[middle:])
        device = self.omega.device
        cuda = device.type == "cuda"
        self.host_padding = getattr(self, "host_padding", None) or HostPadding()
        self.fresh_cache(device)
        if cuda:
            if self.decode_streams is None:
                self.decode_streams = tuple(torch.cuda.Stream(device) for _ in halves)
            current = torch.cuda.current_stream(device)
            for stream in self.decode_streams:
                stream.wait_stream(current)

        @torch.no_grad()
        def run(index):
            with torch.cuda.stream(self.decode_streams[index]) if cuda else nullcontext():
                return self.cached_decode(halves[index], output_limit=output_limit, prefill_size=prefill_size)

        with self.host_padding, ThreadPoolExecutor(len(halves)) as pool:
            futures = [pool.submit(run, index) for index in range(len(halves))]
            wait(futures)
        if cuda:
            for stream in self.decode_streams:
                current.wait_stream(stream)
        for future in futures:
            error = future.exception()
            if error is not None:
                # A worker's traceback holds that half's tensors; an OOM must leave them free for the narrow retry.
                del futures
                raise error.with_traceback(None)
        self.count_decode(stream_batches=1)
        return [answer for future in futures for answer in future.result()]

    @torch.no_grad()
    def cached_decode(self, requests, *, output_limit, prefill_size=None):
        """Greedy cached decode of `requests` in one batch.

        With `prefill_size`, the prompt forward runs in slices of that many requests, so only one slice's prefix
        tables are held at a time; every later token step runs on the whole batch, which reads one table row each.
        """
        if not requests or output_limit == 0:
            return [""] * len(requests)
        if self.cuda_graph_decode_norms:
            self.prepare_decode_norm_graphs()
        if self.cuda_graph_decode_ffn:
            self.prepare_decode_ffn_graphs()
        if self.cuda_graph_decode_qkv:
            self.prepare_decode_qkv_graphs()
        if self.cuda_graph_decode_read:
            self.prepare_decode_read_graphs()
        prefixes = [stream.ids for stream, _, _ in requests]
        width = max(map(len, prefixes))
        device = self.omega.device
        eos = self.tokenizer.eos_token_id
        rows = [((eos,) * (width - len(ids)) + ids) for ids in prefixes]
        with decode_span("decode_input_h2d"):
            ids = torch.tensor(rows, device=device)
        lengths = torch.tensor([len(prefix) for prefix in prefixes])
        host_mask = torch.arange(width + output_limit - 1) >= (width - lengths)[:, None]
        with decode_span("decode_input_h2d"):
            mask = host_mask.to(device)
        positions = (mask.long().cumsum(-1) - 1).clamp_min_(0)
        if len({state is None for _, _, state in requests}) > 1:
            raise ValueError("cached decoding requires a homogeneous state batch")
        if self.wide_eval_prefill is None and not self.host_padding_decode:
            return self.cached_steps(requests, ids, mask, positions, width, output_limit, prefill_size)
        with _PADDING_LOCK:
            self.host_padding = getattr(self, "host_padding", None) or HostPadding()
        with self.host_padding:
            if self.wide_eval_prefill is None:
                return self.cached_steps(requests, ids, mask, positions, width, output_limit, prefill_size,
                                         padding_mask=host_mask)
            return self.cached_steps(requests, ids, mask, positions, width, output_limit, prefill_size, host_mask)

    def cached_steps(self, requests, ids, mask, positions, width, output_limit, prefill_size, host_mask=None,
                     padding_mask=None):
        early_stop = host_mask is not None
        padding_mask = host_mask if padding_mask is None else padding_mask
        eos = self.tokenizer.eos_token_id
        device = ids.device
        size = prefill_size or len(requests)
        caches, hidden, last_tables = [], [], []
        starts = range(0, len(requests), size)

        @torch.no_grad()
        def build(start):
            return self.decode_tables(requests[start:start + size])

        # --overlap-eval-tables: the next slice's tables are built on a worker thread while this slice's prompt
        # forward runs; the same ops on the same stream, so every table is bitwise the same.
        pool = ThreadPoolExecutor(1) if early_stop and self.overlap_eval_tables and len(starts) > 1 else None
        pending = pool.submit(build, starts[0]) if pool else None
        try:
            for index, start in enumerate(starts):
                part = slice(start, start + size)
                tables = pending.result() if pool else build(start)
                if pool and index + 1 < len(starts):
                    pending = pool.submit(build, starts[index + 1])
                delivery, last_table = self.cached_deliveries(tables, width) if tables else (None, None)
                if padding_mask is not None:
                    self.host_padding.mask = padding_mask[part, :width]
                with decode_span("prefill_forward"):
                    out = self.cached_forward(ids[part], mask[part, :width], positions[part, :width],
                                              self.fresh_cache(device) if early_stop else None, delivery)
                caches.append(out.past_key_values)
                hidden.append(out.last_hidden_state[:, -1])
                last_tables.append(last_table)
                del tables, delivery, last_table, out
        finally:
            if pool:
                # On an OOM, let the in-flight build finish and drop it, so the narrow retry starts from free memory.
                pending.cancel()
                pool.shutdown(wait=True)
                pending = None
        cache = merge_caches(caches)
        last_table = None if last_tables[0] is None else self.merge_deliveries(last_tables)
        hidden = torch.cat(hidden)
        lexical_history = ((ids[:, -2:], mask[:, :width][:, -2:])
                           if self.binding is not None and last_table is not None else None)
        del caches, last_tables
        ended = torch.zeros(len(requests), dtype=torch.bool, device=device)
        answers = torch.full((len(requests), output_limit), eos, dtype=torch.long, device=device)
        steps = output_limit
        for offset in range(output_limit):
            # Past this point every token would be EOS, which decoding drops.
            if early_stop and offset and offset % EARLY_STOP_EVERY == 0:
                with decode_span("decode_eos_sync", device_span=False):
                    all_ended = bool(ended.all())
                if all_ended:
                    steps = offset
                    break
            if offset:
                end = width + offset
                if padding_mask is not None:
                    self.host_padding.mask = padding_mask[:, :end]
                options = {} if lexical_history is None else {"lexical_history": lexical_history}
                context = (self.decode_norm_graphs.token_step() if self.cuda_graph_decode_norms else nullcontext())
                ffn_context = (self.decode_ffn_graphs.token_step() if self.cuda_graph_decode_ffn else nullcontext())
                qkv_context = (self.decode_qkv_graphs.token_step() if self.cuda_graph_decode_qkv else nullcontext())
                read_context = (self.decode_read_graphs.token_step() if self.cuda_graph_decode_read else nullcontext())
                with context, ffn_context, qkv_context, read_context:
                    out = self.cached_forward(ids, mask[:, :end], positions[:, end - 1:end], cache, last_table, **options)
                if lexical_history is not None:
                    past_ids, past_valid = lexical_history
                    lexical_history = (torch.cat((past_ids, ids), -1)[:, -2:],
                                       torch.cat((past_valid, mask[:, end - 1:end]), -1)[:, -2:])
                cache, hidden = out.past_key_values, out.last_hidden_state[:, -1]
            logits = self.host.lm_head(hidden)
            cap = self.host.config.final_logit_softcapping
            if cap is not None:
                logits = (logits / cap).tanh() * cap
            token = logits.argmax(-1).masked_fill(ended, eos)
            ended |= token == eos
            answers[:, offset] = token
            ids = token[:, None]
        with decode_span("decode_token_readback", device_span=False):
            rows = answers.tolist()
        resolve_decode_readback()
        if self.decode_token_observer is not None:
            self.decode_token_observer(requests, rows)
        if early_stop:
            # A batch stops early only once all of its requests have ended; one that never does holds the batch.
            unended = sum(eos not in row for row in rows)
            self.count_decode(batches=1, requests=len(requests), token_steps=steps, step_limit=output_limit,
                              early_stops=int(steps < output_limit), unended_requests=unended,
                              batches_held_by_one=int(unended == 1))
        decoded = [self.tokenizer.decode(row[:row.index(eos)] if eos in row else row, skip_special_tokens=True)
                   for row in rows]
        if self.decode_trace is not None:
            self.decode_trace.append({"requests": [(stream, finish, state is not None)
                                                   for stream, finish, state in requests],
                                      "token_ids": rows, "strings": decoded})
        return decoded

    @staticmethod
    def merge_deliveries(deliveries):
        return torch.cat(deliveries)

    def prepare_decode_read_graphs(self, streams=None):
        with _COUNT_LOCK:
            if self.decode_read_graphs is None:
                self.decode_read_graphs = DecodeReadGraphs(self)
        device = self.omega.device
        streams = (torch.cuda.current_stream(device), *(streams or self.eval_streams or ())) if device.type == "cuda" else ()
        self.decode_read_graphs.prepare(device, streams)

    def prepare_decode_qkv_graphs(self, streams=None):
        with _COUNT_LOCK:
            if self.decode_qkv_graphs is None:
                self.decode_qkv_graphs = DecodeQKVGraphs(self.host, self.count_decode)
        device = self.omega.device
        streams = (torch.cuda.current_stream(device), *(streams or self.eval_streams or ())) if device.type == "cuda" else ()
        self.decode_qkv_graphs.prepare(device, streams)

    def prepare_decode_ffn_graphs(self, streams=None):
        with _COUNT_LOCK:
            if self.decode_ffn_graphs is None:
                self.decode_ffn_graphs = DecodeFFNGraphs(self.host, self.count_decode)
        device = self.omega.device
        streams = (torch.cuda.current_stream(device), *(streams or self.eval_streams or ())) if device.type == "cuda" else ()
        self.decode_ffn_graphs.prepare(device, streams)

    def prepare_decode_norm_graphs(self, streams=None):
        with _PADDING_LOCK:
            if self.decode_norm_graphs is None:
                self.decode_norm_graphs = DecodeNormGraphs(self.host, self.count_decode)
        device = self.omega.device
        if streams is None:
            streams = (torch.cuda.current_stream(device),) if device.type == "cuda" else ()
        self.decode_norm_graphs.prepare(device, streams)

    def cached_forward(self, ids, mask, positions, cache, delivery, *, lexical_history=None):
        self.delivery = delivery
        self.delivery_is_table = delivery is not None
        try:
            return self.query_forward(self.host.model, ids, mask[:, -ids.shape[-1]:], lexical_history=lexical_history,
                                      attention_mask=mask, position_ids=positions, past_key_values=cache, use_cache=True)
        finally:
            self.delivery = None
            self.delivery_is_table = False


    @torch.no_grad()
    def decode_batch(self, requests, *, output_limit):
        prefixes = [tuple(zip(*stream.tokens(), strict=True)) for stream, _, _ in requests]
        answers = [[] for _ in requests]
        active = list(range(len(requests)))
        device = self.omega.device
        eos = self.tokenizer.eos_token_id
        tables = self.decode_tables(requests)
        for _ in range(output_limit):
            if not active:
                break
            ids = [(*prefixes[i][0], *answers[i]) for i in active]
            length = max(map(len, ids))
            sizes = torch.tensor([len(row) for row in ids], device=device)
            tokens = torch.tensor([(*row, *((eos,) * (length - len(row)))) for row in ids], device=device)
            mask = torch.arange(length, device=device) < sizes[:, None]
            if tables:
                self.delivery = self.recompute_delivery(tables, active, length)
                self.delivery_is_table = True
            try:
                hidden = self.query_forward(self.host.model, tokens, mask, attention_mask=mask,
                                            use_cache=False).last_hidden_state
            finally:
                self.delivery = None
                self.delivery_is_table = False
            logits = self.host.lm_head(hidden[torch.arange(len(ids), device=device), sizes - 1])
            cap = self.host.config.final_logit_softcapping
            if cap is not None:
                logits = (logits / cap).tanh() * cap
            next_active = []
            for i, token in zip(active, logits.argmax(-1).tolist(), strict=True):
                if token != eos:
                    answers[i].append(token)
                    next_active.append(i)
            active = next_active
        return [self.tokenizer.decode(row, skip_special_tokens=True) for row in answers]
