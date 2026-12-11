"""Frozen single-token QKV/norm/rotary islands; caches and attention stay eager."""

import inspect
import threading
from contextlib import contextmanager

import torch
from transformers.models.gemma3.modeling_gemma3 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    eager_attention_forward,
)


def qkv_prelude(attention, hidden, cos, sin):
    shape = (*hidden.shape[:-1], -1, attention.head_dim)
    query = attention.q_proj(hidden).view(shape).transpose(1, 2)
    key = attention.k_proj(hidden).view(shape).transpose(1, 2)
    value = attention.v_proj(hidden).view(shape).transpose(1, 2)
    query = attention.q_norm(query)
    key = attention.k_norm(key)
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    return query, key, value


class QKVGraph:
    def __init__(self, attention, rows, device, stream, pool):
        self.hidden = torch.zeros((rows, 1, attention.q_proj.in_features), device=device)
        self.cos = torch.ones((rows, 1, attention.head_dim), device=device)
        self.sin = torch.zeros_like(self.cos)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                qkv_prelude(attention, self.hidden, self.cos, self.sin)
        with torch.cuda.graph(self.graph, stream=stream, pool=pool):
            self.outputs = qkv_prelude(attention, self.hidden, self.cos, self.sin)
        current.wait_stream(stream)

    def __call__(self, hidden, cos, sin):
        self.hidden.copy_(hidden)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self.graph.replay()
        return tuple(output.clone() for output in self.outputs)


class DecodeQKVGraphs:
    MAX_ROWS = 4
    MAX_STREAMS = 3

    def __init__(self, host, count):
        self.attentions = tuple(layer.self_attn for layer in host.model.layers)
        self.count = count
        self.graphs, self.ready, self.failed_streams = {}, set(), set()
        self.local = threading.local()
        self.device = torch.device("cpu")
        self.supported = True
        for index, attention in enumerate(self.attentions):
            original = attention.forward
            parameters = set(inspect.signature(original).parameters)
            modern = {"hidden_states", "position_embeddings", "attention_mask", "past_key_values", "kwargs"}
            legacy = modern | {"cache_position"}
            if type(attention).__name__ != "Gemma3Attention" or parameters not in (modern, legacy):
                self.supported = False
                continue
            attention.forward = self.wrap(attention, index, original, parameters == modern)

    def active(self, hidden):
        return (getattr(self.local, "active", False) and not torch.is_grad_enabled()
                and hidden.device.type == "cuda")

    def wrap(self, attention, index, original, modern):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            if not self.active(hidden_states):
                return original(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                                past_key_values=past_key_values, **kwargs)
            cos, sin = position_embeddings
            query, key, value = self.replay(hidden_states, cos, sin, index)
            cache_position = None if modern else kwargs.pop("cache_position", None)
            if past_key_values is not None:
                cache_args = () if modern else ({"sin": sin, "cos": cos, "cache_position": cache_position},)
                key, value = past_key_values.update(key, value, attention.layer_idx, *cache_args)
            implementation = attention.config._attn_implementation
            if modern:
                interface = ALL_ATTENTION_FUNCTIONS.get_interface(implementation, eager_attention_forward)
            else:
                interface = (eager_attention_forward if implementation == "eager"
                             else ALL_ATTENTION_FUNCTIONS[implementation])
            output, weights = interface(attention, query, key, value, attention_mask,
                                        dropout=attention.attention_dropout if attention.training else 0.0,
                                        scaling=attention.scaling, sliding_window=attention.sliding_window, **kwargs)
            output = output.reshape(*hidden_states.shape[:-1], -1).contiguous()
            return attention.o_proj(output), weights
        return forward

    def replay(self, hidden, cos, sin, index):
        stream = self.local.stream
        key = (stream, hidden.shape[0])
        graph = self.graphs.get((*key, index))
        attention = self.attentions[index]
        valid = (graph is not None and stream not in self.failed_streams
                 and index == self.local.next_layer and self.local.key in (None, key)
                 and hidden.ndim == 3 and hidden.shape[1:] == (1, attention.q_proj.in_features)
                 and cos.shape == sin.shape == (hidden.shape[0], 1, attention.head_dim)
                 and hidden.dtype == cos.dtype == sin.dtype == torch.float32
                 and hidden.device == cos.device == sin.device
                 and hidden.is_contiguous() and cos.is_contiguous() and sin.is_contiguous())
        if not valid:
            self.failed_streams.add(stream)
            self.local.misses += 1
            return qkv_prelude(attention, hidden, cos, sin)
        self.local.key, self.local.next_layer = key, index + 1
        output = graph(hidden, cos, sin)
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
        if not self.supported or not self.attentions:
            raise ValueError("decode QKV graphs require supported Gemma3Attention forwards")
        for attention in self.attentions:
            modules = (attention.q_proj, attention.k_proj, attention.v_proj, attention.q_norm, attention.k_norm)
            if any(p.requires_grad or p.dtype != torch.float32 or not p.is_contiguous()
                   for module in modules for p in module.parameters()):
                raise ValueError("decode QKV graphs require frozen contiguous FP32 host weights")
            if any(module._forward_hooks or module._forward_pre_hooks for root in modules for module in root.modules()):
                raise ValueError("decode QKV graphs do not capture modules with forward hooks")
        for stream in streams.values():
            key = (device, stream.cuda_stream)
            if len(self.ready) >= self.MAX_STREAMS:
                raise ValueError("decode QKV graphs support at most three execution streams")
            capture_stream = torch.cuda.Stream(device=device)
            for rows in range(1, self.MAX_ROWS + 1):
                pool = torch.cuda.graph_pool_handle()
                for index, attention in enumerate(self.attentions):
                    self.graphs[(stream.cuda_stream, rows, index)] = QKVGraph(
                        attention, rows, device, capture_stream, pool)
                    self.count(graph_qkv_captures=1)
            self.ready.add(key)

    @contextmanager
    def token_step(self):
        if getattr(self.local, "active", False):
            raise RuntimeError("decode QKV graph steps cannot nest")
        self.local.active = True
        self.local.stream = (torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None)
        self.local.key, self.local.next_layer = None, 0
        self.local.replays = self.local.misses = 0
        try:
            yield
        finally:
            if self.local.next_layer not in (0, len(self.attentions)):
                self.failed_streams.add(self.local.stream)
                self.local.misses += 1
            self.local.active = False
            self.count(graph_qkv_replays=self.local.replays, graph_qkv_misses=self.local.misses)
