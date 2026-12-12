"""Tests for the high-level SharedBoard API and committed sample split-evidence banks."""

from __future__ import annotations

from pathlib import Path

import torch

from shared_board import KEYS, SharedBoard
from shared_board.data.p4_realistic_eval import load_bank

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shared_board_empty_read_is_bitwise_zero():
    board = SharedBoard.empty(value_dim=64)
    q = torch.randn(4, 5, KEYS)
    out = board.read(q)
    assert out.shape == (4, 5, 64)
    assert out.dtype == q.dtype
    assert bool((out == 0).all())
    assert board.is_empty
    assert board.feature_dim == 2432
    assert board.rank_ceiling == 2416
    assert board.memory_bytes == (2432 * 2432 + 2432 * 64) * 8


def test_shared_board_commutativity_and_merge():
    torch.manual_seed(7)
    empty = SharedBoard.empty(value_dim=32)
    chunks = [
        (torch.randn(10, KEYS), torch.randn(10, 32), torch.rand(10).clamp_min(0.1))
        for _ in range(4)
    ]

    seq_fwd = empty
    for k, v, g in chunks:
        seq_fwd = seq_fwd.write(k, v, write_gates=g)

    seq_rev = empty
    for k, v, g in reversed(chunks):
        seq_rev = seq_rev.write(k, v, write_gates=g)

    merged = SharedBoard.merge(empty.write(k, v, write_gates=g) for k, v, g in chunks)

    queries = torch.randn(8, KEYS)
    out_fwd = seq_fwd.read(queries)
    out_rev = seq_rev.read(queries)
    out_mrg = merged.read(queries)

    assert torch.allclose(out_fwd, out_rev, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_fwd, out_mrg, atol=1e-5, rtol=1e-5)
    assert merged.write_count == 40


def test_shared_board_null_anchors_suppress_filler_without_hurting_facts():
    torch.manual_seed(11)
    bg = torch.randn(1, KEYS)
    fact_k = 0.7 * bg + 0.3 * torch.randn(24, KEYS)
    fact_v = torch.randn(24, 32)
    fact_v = fact_v / fact_v.norm(dim=-1, keepdim=True)
    filler_k = 0.85 * bg + 0.15 * torch.randn(12, KEYS)

    base_board = SharedBoard.empty(32).write(fact_k, fact_v)
    leak_before = base_board.read(filler_k).norm(dim=-1).mean().item()

    null_board = base_board.write(
        filler_k,
        torch.ones(12, 32),
        write_gates=torch.ones(12),
        value_gates=torch.zeros(12),
    )
    table = null_board.solve()
    leak_after = null_board.read(filler_k, table=table).norm(dim=-1).mean().item()
    fact_cos = torch.nn.functional.cosine_similarity(
        null_board.read(fact_k, table=table), fact_v, dim=-1
    ).mean().item()

    assert leak_after < leak_before * 0.05
    assert fact_cos > 0.99


def test_shared_board_autograd_flows_to_all_inputs():
    torch.manual_seed(19)
    keys = torch.randn(6, KEYS, requires_grad=True)
    values = torch.randn(6, 16, requires_grad=True)
    write_gates = torch.full((6,), 0.6, requires_grad=True)
    value_gates = torch.full((6,), 0.8, requires_grad=True)
    queries = torch.randn(3, KEYS, requires_grad=True)

    board = SharedBoard.empty(16).write(
        keys, values, write_gates=write_gates, value_gates=value_gates
    )
    out = board.read(queries)
    loss = out.square().mean()
    loss.backward()

    for tensor in (keys, values, write_gates, value_gates, queries):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum().item() > 0.0


def test_committed_sample_datasets_load_cleanly():
    for name, expected in (("sample_train.jsonl", 256), ("sample_dev.jsonl", 64)):
        path = REPO_ROOT / "data" / name
        assert path.exists(), f"missing committed sample dataset: {path}"
        examples = list(load_bank(path))
        assert len(examples) == expected
        first = examples[0]
        assert len(first.episode.agent_texts) == 4
        assert len(first.episode.jobs) == 2
        assert first.family == "passage"
        for job in first.episode.jobs:
            assert job.requester != job.researcher
            assert job.answer in first.episode.agent_texts[job.researcher]
            assert job.answer not in first.episode.agent_texts[job.requester]
