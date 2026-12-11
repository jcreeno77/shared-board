"""Fixed-shape, frozen Gemma decoder tails; attention and P4 hooks stay eager."""

import inspect
import threading
from contextlib import contextmanager

import torch


def ffn_tail(layer, hidden, residual):
    hidden = layer.post_attention_layernorm(hidden)
    hidden = residual + hidden
    residual = hidden
    hidden = layer.pre_feedforward_layernorm(hidden)
    hidden = layer.mlp(hidden)
    hidden = layer.post_feedforward_layernorm(hidden)
    return residual + hidden


class TailGraph:
    def __init__(self, layer, shape, device, stream, pool):
        self.hidden = torch.zeros(shape, device=device)
        self.residual = torch.zeros_like(self.hidden)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                ffn_tail(layer, self.hidden, self.residual)
        with torch.cuda.graph(self.graph, stream=stream, pool=pool):
            self.output = ffn_tail(layer, self.hidden, self.residual)
        current.wait_stream(stream)

    def __call__(self, hidden, residual):
        self.hidden.copy_(hidden)
        self.residual.copy_(residual)
        self.graph.replay()
        return self.output.clone()


class DecodeFFNGraphs:
    MAX_ROWS = 4
    MAX_STREAMS = 3

    def __init__(self, host, count):
        self.layers, self.count = tuple(host.model.layers), count
        self.graphs, self.ready, self.failed_streams = {}, set(), set()
        self.local = threading.local()
        self.device = torch.device("cpu")
        self.supported = True
        for index, layer in enumerate(self.layers):
            original = layer.forward
            parameters = set(inspect.signature(original).parameters)
            modern = {"hidden_states", "position_embeddings", "attention_mask", "position_ids",
                      "past_key_values", "kwargs"}
            legacy = {"hidden_states", "position_embeddings_global", "position_embeddings_local", "attention_mask",
                      "position_ids", "past_key_values", "output_attentions", "use_cache", "cache_position", "kwargs"}
            if type(layer).__name__ != "Gemma3DecoderLayer" or parameters not in (modern, legacy):
                self.supported = False
                continue
            layer.forward = (self.wrap_modern(layer, index, original) if parameters == modern
                             else self.wrap_legacy(layer, index, original))

    def active(self, hidden):
        return (getattr(self.local, "active", False) and not torch.is_grad_enabled()
                and hidden.device.type == "cuda")

    def wrap_modern(self, layer, index, original):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, position_ids=None,
                    past_key_values=None, **kwargs):
            options = dict(position_embeddings=position_embeddings, attention_mask=attention_mask,
                           position_ids=position_ids, past_key_values=past_key_values, **kwargs)
            if not self.active(hidden_states):
                return original(hidden_states, **options)
            hidden, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states), **options)
            return self.replay(hidden, hidden_states, index)
        return forward

    def wrap_legacy(self, layer, index, original):
        def forward(hidden_states, position_embeddings_global, position_embeddings_local, attention_mask=None,
                    position_ids=None, past_key_values=None, output_attentions=False, use_cache=False,
                    cache_position=None, **kwargs):
            options = dict(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                           output_attentions=output_attentions, use_cache=use_cache, cache_position=cache_position,
                           **kwargs)
            if not self.active(hidden_states):
                return original(hidden_states, position_embeddings_global, position_embeddings_local, **options)
            position_embeddings = (position_embeddings_local if layer.self_attn.is_sliding
                                   else position_embeddings_global)
            hidden, weights = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states),
                                             position_embeddings=position_embeddings, **options)
            output = (self.replay(hidden, hidden_states, index),)
            return (*output, weights) if output_attentions else output
        return forward

    def replay(self, hidden, residual, index):
        stream = self.local.stream
        key = (stream, hidden.shape[0])
        graph = self.graphs.get((*key, index))
        valid = (graph is not None and stream not in self.failed_streams
                 and index == self.local.next_layer and self.local.key in (None, key)
                 and hidden.shape == residual.shape and hidden.ndim == 3 and hidden.shape[1] == 1
                 and hidden.dtype == residual.dtype == torch.float32
                 and hidden.is_contiguous() and residual.is_contiguous())
        if not valid:
            self.failed_streams.add(stream)
            self.local.misses += 1
            return ffn_tail(self.layers[index], hidden, residual)
        self.local.key, self.local.next_layer = key, index + 1
        output = graph(hidden, residual)
        self.local.replays += 1
        return output

    @torch.no_grad()
    def prepare(self, device, streams):
        self.device = device
        if device.type != "cuda":
            return
        streams = {stream.cuda_stream: stream for stream in streams
                   if (device, stream.cuda_stream) not in self.ready}
        if not streams:
            return
        if not self.supported or not self.layers:
            raise ValueError("decode FFN graphs require supported Gemma3DecoderLayer forwards")
        for layer in self.layers:
            modules = (layer.post_attention_layernorm, layer.pre_feedforward_layernorm,
                       layer.mlp, layer.post_feedforward_layernorm)
            if any(p.requires_grad or p.dtype != torch.float32 or not p.is_contiguous()
                   for module in modules for p in module.parameters()):
                raise ValueError("decode FFN graphs require frozen contiguous FP32 host weights")
            if any(module._forward_hooks or module._forward_pre_hooks for root in modules for module in root.modules()):
                raise ValueError("decode FFN graphs do not capture modules with forward hooks")
        for stream in streams.values():
            key = (device, stream.cuda_stream)
            if key in self.ready:
                continue
            if len(self.ready) >= self.MAX_STREAMS:
                raise ValueError("decode FFN graphs support at most three execution streams")
            capture_stream = torch.cuda.Stream(device=device)
            for rows in range(1, self.MAX_ROWS + 1):
                pool = torch.cuda.graph_pool_handle()
                for index, layer in enumerate(self.layers):
                    shape = (rows, 1, layer.hidden_size)
                    self.graphs[(stream.cuda_stream, rows, index)] = TailGraph(layer, shape, device, capture_stream, pool)
                    self.count(graph_ffn_captures=1)
            self.ready.add(key)

    @contextmanager
    def token_step(self):
        if getattr(self.local, "active", False):
            raise RuntimeError("decode FFN graph steps cannot nest")
        stream = (torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None)
        self.local.active = True
        self.local.replays = self.local.misses = self.local.next_layer = 0
        self.local.key = None
        self.local.stream = stream
        try:
            yield
        finally:
            if self.local.next_layer not in (0, len(self.layers)):
                self.failed_streams.add(self.local.stream)
                self.local.misses += 1
            self.local.active = False
            self.count(graph_ffn_replays=self.local.replays, graph_ffn_misses=self.local.misses)
