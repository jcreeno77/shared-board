"""Bounded query-feature and injection islands; the shared board stays eager."""

import threading
from contextlib import contextmanager

import torch


class ReadGraph:
    def __init__(self, operation, inputs, stream, pool):
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        for target, value in zip(self.inputs, inputs, strict=True):
            target.copy_(value)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                operation(*self.inputs)
        with torch.cuda.graph(self.graph, stream=stream, pool=pool):
            self.output = operation(*self.inputs)
        current.wait_stream(stream)

    def __call__(self, *inputs):
        for target, value in zip(self.inputs, inputs, strict=True):
            target.copy_(value)
        self.graph.replay()
        return self.output.clone()


class DecodeReadGraphs:
    MAX_ROWS = 4
    MAX_STREAMS = 3

    def __init__(self, runner):
        self.runner = runner
        self.features, self.inject = runner.features, runner.inject
        self.graphs, self.ready = {}, set()
        self.signature = None
        self.local = threading.local()
        self.device = torch.device('cpu')
        self.sites = [('0', 0, runner.write_keys[0])]
        self.sites.extend((name, min(index, len(runner.write_keys) - 1), project)
                          for index, (name, project) in enumerate(runner.read_keys.items(), 1))
        runner.features = self.query
        runner.inject = self.injection

    def active(self, hidden):
        return (getattr(self.local, 'active', False) and not torch.is_grad_enabled()
                and hidden.device.type == 'cuda')

    def replay(self, key, inputs, eager):
        hidden = inputs[0]
        if not self.active(hidden):
            return eager(*inputs)
        graph = self.graphs.get((self.local.stream, hidden.shape[0], *key))
        valid = (graph is not None and hidden.ndim == 3 and hidden.shape[1] == 1
                 and len(inputs) == len(graph.inputs)
                 and all(a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                         for a, b in zip(inputs, graph.inputs, strict=True)))
        if not valid:
            self.local.misses += 1
            return eager(*inputs)
        self.local.replays += 1
        return graph(*inputs)

    def query(self, hidden, depth, project, cue=None):
        name = next((name for name, d, p in self.sites if d == depth and p is project), None)
        inputs = (hidden,) if cue is None else (hidden, cue)
        return self.replay(('query', name, cue is not None), inputs,
                           lambda h, *c: self.features(h, depth, project, c[0] if c else None))

    def injection(self, hidden, name, value, bound):
        return self.replay(('inject', name), (hidden, value, bound),
                           lambda h, v, b: self.inject(h, name, v, b))

    @torch.no_grad()
    def prepare(self, device, streams):
        self.device = device
        if device.type != 'cuda':
            return
        runner = self.runner
        roots = (runner.write_keys, runner.read_keys, runner.read_gates, runner.match_gates)
        parameters = tuple(p for root in roots for p in root.parameters())
        signature = (tuple((id(p), p.data_ptr(), p._version) for p in (*parameters, runner.omega)),
                     runner.floor, getattr(runner, "limiter_tau", None))
        if signature != self.signature:
            self.graphs.clear()
            self.ready.clear()
            self.signature = signature
        streams = {s.cuda_stream: s for s in streams if s.cuda_stream not in self.ready}
        if len(self.ready | streams.keys()) > self.MAX_STREAMS:
            return
        if (any(p.dtype != torch.float32 or not p.is_contiguous() for p in parameters)
                or any(m._forward_hooks or m._forward_pre_hooks for root in roots for m in root.modules())
                or runner.compiled_inject is not None):
            self.graphs.clear()
            self.ready.clear()
            return
        width = runner.host.config.hidden_size
        for stream_id in streams:
            capture = torch.cuda.Stream(device=device)
            for rows in range(1, self.MAX_ROWS + 1):
                hidden = torch.ones((rows, 1, width), device=device)
                cue = torch.zeros((rows, 1, runner.omega.shape[-2]), device=device)
                value = torch.ones((rows, 1, 128), device=device)
                bound = torch.ones((rows, 1, 1), device=device)
                pool = torch.cuda.graph_pool_handle()
                for name, depth, project in self.sites:
                    operations = [
                        (('query', name, False), lambda h, d=depth, p=project: self.features(h, d, p), (hidden,)),
                        (('query', name, True), lambda h, c, d=depth, p=project: self.features(h, d, p, c), (hidden, cue)),
                        (('inject', name), lambda h, v, b, n=name: self.inject(h, n, v, b), (hidden, value, bound)),
                    ]
                    for key, operation, inputs in operations:
                        try:
                            graph = ReadGraph(operation, inputs, capture, pool)
                        except RuntimeError:
                            graph = None
                        self.graphs[(stream_id, rows, *key)] = graph
            self.ready.add(stream_id)

    @contextmanager
    def token_step(self):
        if getattr(self.local, 'active', False):
            raise RuntimeError('decode read graph steps cannot nest')
        self.local.active = True
        self.local.stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == 'cuda' else None
        self.local.replays = self.local.misses = 0
        try:
            yield
        finally:
            self.local.active = False
            self.runner.count_decode(graph_read_replays=self.local.replays, graph_read_misses=self.local.misses)
