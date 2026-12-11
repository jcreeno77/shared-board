"""Wall and optional CUDA stream spans; never synchronize to collect timings."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import torch


_ACTIVE = ContextVar("device_stage_timer", default=None)
_HOST_ONLY = frozenset({"data_episode_prep", "episode_sampling", "worker_dispatch", "worker_gather"})


class DeviceStageTimer:
    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device)
        self.spans = []
        self.stack = []
        self.wall = {}
        self.workers = {}

    def record(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    @contextmanager
    def stage(self, stages, name):
        span = None
        if name not in _HOST_ONLY:
            span = [name, self.record(), None, self.stack[-1] if self.stack else None]
            self.stack.append(len(self.spans))
            self.spans.append(span)
        start = perf_counter()
        try:
            yield
        finally:
            seconds = perf_counter() - start
            stages[name] = stages.get(name, 0.0) + seconds
            self.wall[name] = self.wall.get(name, 0.0) + seconds
            if span is not None:
                span[2] = self.record()
                self.stack.pop()

    def resolve(self):
        if not self.spans:
            return {}, 0.0
        # All events are on one stream; the final outer span ends last.
        last = next(end for _, _, end, parent in reversed(self.spans) if parent is None)
        if not last.query():
            return None, None
        stages = {}
        exclusive = []
        for name, start, end, parent in self.spans:
            ms = start.elapsed_time(end)
            stages[name] = stages.get(name, 0.0) + ms
            exclusive.append(ms)
            if parent is not None:
                exclusive[parent] -= ms
        # The rank-zero envelope includes host gaps between individual microsteps.
        covered = sum(ms for (name, *_), ms in zip(self.spans, exclusive, strict=True)
                      if name != "rank_zero_microsteps")
        return stages, covered

    def fields(self, update_ms):
        stages, covered = self.resolve()
        return {
            "stage_wall_ms": self.wall_ms(),
            "stage_device_ms": stages,
            "worker_stage_device_ms": self.workers,
            "launch_gap_ms": None if covered is None else update_ms - covered,
        }

    def wall_ms(self):
        return {name: seconds * 1000 for name, seconds in self.wall.items()}


@contextmanager
def device_stage_timing(device):
    if device is None or device.type != "cuda":
        yield None
        return
    timer = DeviceStageTimer(device)
    token = _ACTIVE.set(timer)
    try:
        yield timer
    finally:
        _ACTIVE.reset(token)


def active_device_stage_timer():
    return _ACTIVE.get()


@contextmanager
def stage_timer(stages, name):
    if stages is None:
        yield
        return
    device_timer = active_device_stage_timer()
    if device_timer is not None:
        with device_timer.stage(stages, name):
            yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        stages[name] = stages.get(name, 0.0) + (perf_counter() - start)
