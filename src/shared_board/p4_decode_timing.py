"""Opt-in split-dispatch wall and current-stream event telemetry."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

import torch

from shared_board.fit_stage_timing import DeviceStageTimer


_ACTIVE = ContextVar("p4_decode_timing", default=None)
TRACE_RANGE = "serial_prefix_dev_chunk"


class DecodeTiming:
    def __init__(self, device, *, nvtx=False):
        self.nvtx = nvtx
        self.timer = DeviceStageTimer(device) if device.type == "cuda" and not nvtx else None
        self.wall = {}
        self.device = Counter()
        self.calls = Counter()

    @contextmanager
    def span(self, name, *, device_span=True):
        self.calls[name] += 1
        if self.timer is not None and device_span:
            with self.timer.stage(self.wall, name):
                yield
            return
        start = perf_counter()
        try:
            with torch.cuda.nvtx.range(name) if self.nvtx else nullcontext():
                yield
        finally:
            self.wall[name] = self.wall.get(name, 0.0) + perf_counter() - start

    def after_readback(self):
        if self.timer is not None and self.timer.spans:
            stages, _ = self.timer.resolve()
            if stages is not None:
                self.device.update(stages)
                self.timer.spans.clear()
                self.timer.wall.clear()

    def fields(self):
        return {
            "stage_wall_ms": {name: value * 1000 for name, value in self.wall.items()},
            "stage_device_ms": None if self.timer is None else dict(self.device),
            "stage_calls": dict(self.calls),
            "unresolved_device_spans": 0 if self.timer is None else len(self.timer.spans),
        }


@contextmanager
def decode_timing(device, *, nvtx=False):
    timing = DecodeTiming(device, nvtx=nvtx)
    token = _ACTIVE.set(timing)
    try:
        yield timing
    finally:
        _ACTIVE.reset(token)


def decode_span(name, *, device_span=True):
    timing = _ACTIVE.get()
    return nullcontext() if timing is None else timing.span(name, device_span=device_span)


def resolve_decode_readback():
    if (timing := _ACTIVE.get()) is not None:
        timing.after_readback()
