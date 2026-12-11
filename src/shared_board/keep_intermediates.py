"""Bounded selective retention for pure projections in checkpointed regions."""
from functools import partial

import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts


MM = torch.ops.aten.mm.default
ADDMM = torch.ops.aten.addmm.default
BMM = torch.ops.aten.bmm.default
MAX_OUTPUT_BYTES = 2 * 1024**2


def projection_contexts(*, max_width=None):
    def policy(ctx, op, *args, **kwargs):
        if op not in (MM, ADDMM, BMM):
            return CheckpointPolicy.PREFER_RECOMPUTE
        left, right = args[1:3] if op is ADDMM else args[:2]
        width = right.shape[-1]
        if max_width is not None and width > max_width:
            return CheckpointPolicy.PREFER_RECOMPUTE
        size = left.numel() // max(1, left.shape[-1]) * width * left.element_size()
        selected = 0 < size <= MAX_OUTPUT_BYTES
        return CheckpointPolicy.MUST_SAVE if selected else CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(policy)


def decoder_contexts(model):
    if model.config.model_type != "gemma3_text":
        raise ValueError("--keep-intermediates requires a Gemma 3 text decoder")
    return partial(projection_contexts, max_width=model.config.hidden_size)
