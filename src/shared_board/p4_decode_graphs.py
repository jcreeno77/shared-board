"""Bounded CUDA graph islands for inference-only, single-token Gemma RMSNorms."""

import threading
from contextlib import contextmanager

import torch


def rms_norm(x, weight, eps):
    output = x.float()
    output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


class NormGraph:
    def __init__(self, shape, eps, device):
        self.input = torch.zeros(shape, device=device)
        self.weight = torch.zeros(shape[-1], device=device)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                rms_norm(self.input, self.weight, eps)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = rms_norm(self.input, self.weight, eps)
        current.wait_stream(stream)

    def __call__(self, x, weight):
        self.input.copy_(x)
        self.weight.copy_(weight)
        self.graph.replay()
        return self.output.clone()


class DecodeNormGraphs:
    MAX_ROWS = 4
    MAX_STREAMS = 3

    def __init__(self, host, count):
        self.config, self.count = host.config, count
        self.graphs, self.ready = {}, set()
        self.local = threading.local()
        self.norms = []
        for name, module in host.named_modules():
            if type(module).__name__ == "Gemma3RMSNorm":
                self.norms.append((name, module))
                original = module.forward
                module.forward = self.wrap(module, original)

    def wrap(self, module, original):
        def forward(x):
            if not getattr(self.local, "active", False) or torch.is_grad_enabled() or x.device.type != "cuda":
                return original(x)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            return self.replay(x, module, original, stream)
        return forward

    def replay(self, x, module, original, stream):
        graph = self.graphs.get((stream, tuple(x.shape), module.eps))
        if (graph is None or x.dtype != torch.float32 or module.weight.dtype != torch.float32
                or not x.is_contiguous() or not module.weight.is_contiguous()):
            self.local.misses += 1
            return original(x)
        result = graph(x, module.weight)
        self.local.replays += 1
        return result

    @torch.no_grad()
    def prepare(self, device, streams):
        if device.type != "cuda":
            return
        config = self.config
        shapes = set()
        for name, module in self.norms:
            for rows in range(1, self.MAX_ROWS + 1):
                if name.endswith("q_norm"):
                    shape = (rows, config.num_attention_heads, 1, config.head_dim)
                elif name.endswith("k_norm"):
                    shape = (rows, config.num_key_value_heads, 1, config.head_dim)
                else:
                    shape = (rows, 1, config.hidden_size)
                shapes.add((shape, module.eps))
        for stream in streams:
            key = (device, stream.cuda_stream)
            if key in self.ready:
                continue
            if len(self.ready) >= self.MAX_STREAMS:
                raise ValueError("decode norm graphs support at most three execution streams")
            for shape, eps in sorted(shapes):
                self.graphs[(stream.cuda_stream, shape, eps)] = NormGraph(shape, eps, device)
                self.count(graph_norm_captures=1)
            self.ready.add(key)

    @contextmanager
    def token_step(self):
        previous = getattr(self.local, "active", False)
        old_counts = getattr(self.local, "replays", 0), getattr(self.local, "misses", 0)
        self.local.active = True
        self.local.replays = self.local.misses = 0
        try:
            yield
        finally:
            self.count(graph_norm_replays=self.local.replays, graph_norm_misses=self.local.misses)
            self.local.active = previous
            self.local.replays, self.local.misses = old_counts
