"""Unit and parity tests for BASED 2nd-order Block-Taylor primal ridge P4."""

import pytest
import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from shared_board.p4_realistic_capacity import CapacityP4Runner, CausalWrites, T4_PORT_CAPACITY
from shared_board.p4_realistic_runner import Stream, VALUE_WIDTH
from shared_board.p4_taylor_primal import (
    TAYLOR_FEATURE_WIDTH,
    TAYLOR_GROUPS,
    TAYLOR_TAU,
    TaylorPrimalP4Runner,
    taylor_features,
    taylor_gram_and_kernel,
    taylor_kernel,
    taylor_prefix_tables,
    taylor_primal_moments,
    taylor_primal_solve,
)


class _DummyTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 20) for c in text] or [3]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (i % 26)) for i in ids if not (skip_special_tokens and i in (1, 2)))


class _DummyJob:
    def __init__(self, requester, answer):
        self.requester = requester
        self.answer = answer


def _tiny_gemma():
    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["full_attention"] * 16,
    )
    torch.manual_seed(11)
    return Gemma3ForCausalLM(cfg).eval()


def test_taylor_kernel_matches_explicit_features_forward_and_backward():
    torch.manual_seed(3)
    q = torch.randn(2, 7, 256, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 11, 256, dtype=torch.float64, requires_grad=True)

    # Explicit 2433-d feature inner product
    q1 = q.detach().clone().requires_grad_(True)
    k1 = k.detach().clone().requires_grad_(True)
    phi_q = taylor_features(q1)
    phi_k = taylor_features(k1)
    assert phi_q.shape[-1] == TAYLOR_FEATURE_WIDTH == 2433
    torch.testing.assert_close(phi_q.norm(dim=-1), torch.ones(2, 7, dtype=torch.float64), atol=1e-5, rtol=1e-5)
    k_explicit = phi_q @ phi_k.mT

    # Analytic kernel
    k_analytic = taylor_kernel(q, k)
    torch.testing.assert_close(k_analytic, k_explicit, atol=1e-13, rtol=1e-13)

    # Gram + kernel helper
    gram_a, kern_a = taylor_gram_and_kernel(q, k)
    torch.testing.assert_close(kern_a, k_explicit, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(gram_a, phi_k @ phi_k.mT, atol=1e-13, rtol=1e-13)

    # Exact backward parity
    w = torch.randn_like(k_explicit)
    (k_explicit * w).sum().backward()
    (k_analytic * w).sum().backward()
    torch.testing.assert_close(q.grad, q1.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k.grad, k1.grad, atol=1e-12, rtol=1e-12)


def test_taylor_zero_padding_has_no_nan():
    a = torch.zeros(3, 5, 256, dtype=torch.float32, requires_grad=True)
    k = taylor_kernel(a, a)
    assert torch.isfinite(k).all()
    k.sum().backward()
    assert torch.isfinite(a.grad).all()


def test_primal_and_dual_ridge_exact_equivalence():
    torch.manual_seed(17)
    w, q_n = 36, 9
    # Use smaller groups=8 -> D=1+8*(32+528)=4481 or default groups=16 -> D=2433
    addr = torch.randn(3, w, 256, dtype=torch.float32)
    gates = torch.sigmoid(torch.randn(3, w, dtype=torch.float32))
    values = torch.randn(3, w, VALUE_WIDTH, dtype=torch.float32)
    q_addr = torch.randn(1, q_n, 256, dtype=torch.float32)
    ticks = tuple(range(1, w + 1))
    writes = CausalWrites(ticks=ticks, features=addr, values=values, gates=gates)

    # Dual table via taylor_prefix_tables with LeadingCholesky
    read_ticks = (10, 20, 36, 37, 37, 37, 37, 37, 37)
    board, indices = taylor_prefix_tables(writes, read_ticks, spd=True, fused="function")
    idx_t = torch.tensor([indices], dtype=torch.long)
    dual_val, dual_norm = board.read(1, q_addr, idx_t)

    # Explicit primal solve at each prefix
    for pos, tick in enumerate(read_ticks):
        end = sum(1 for t in ticks if t < tick)
        gram, moment = taylor_primal_moments(addr[1, :end], gates[1, :end], values[1, :end])
        table, p_norm = taylor_primal_solve(gram, moment)
        p_val = (taylor_features(q_addr[0, pos : pos + 1].double()) @ table).float()
        torch.testing.assert_close(dual_val[0, pos : pos + 1], p_val, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dual_norm[0, pos, 0], p_norm.float(), atol=1e-5, rtol=1e-5)


def test_primal_and_dual_ridge_exact_backward_fp64():
    torch.manual_seed(17)
    w, q_n = 11, 5
    addr = torch.randn(3, w, 256, dtype=torch.float64)
    gates = torch.full((3, w), 0.1, dtype=torch.float64)
    values = torch.randn(3, w, VALUE_WIDTH, dtype=torch.float64)
    q_addr = torch.randn(1, q_n, 256, dtype=torch.float64)
    ticks = tuple(range(1, w + 1))
    read_ticks = (5, 8, 11, 12, 12)

    a_d, g_d, v_d, q_d = (t.clone().requires_grad_(True) for t in (addr, gates, values, q_addr))
    writes = CausalWrites(ticks=ticks, features=a_d, values=v_d, gates=g_d)
    board, indices = taylor_prefix_tables(writes, read_ticks, spd=True, fused="function")
    val_d, norm_d = board.read(1, q_d, torch.tensor([indices]))
    (val_d.sum() + norm_d.sum()).backward()

    a_p, g_p, v_p, q_p = (t.clone().requires_grad_(True) for t in (addr, gates, values, q_addr))
    tot = 0.0
    for pos, tick in enumerate(read_ticks):
        end = sum(1 for t in ticks if t < tick)
        gm, mm = taylor_primal_moments(a_p[1, :end], g_p[1, :end], v_p[1, :end])
        tab, nm = taylor_primal_solve(gm, mm)
        val_p = taylor_features(q_p[0, pos : pos + 1]) @ tab
        tot = tot + val_p.sum() + nm.sum()
    tot.backward()

    for actual, expected in ((a_d.grad, a_p.grad), (g_d.grad, g_p.grad), (v_d.grad, v_p.grad), (q_d.grad, q_p.grad)):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


def test_primal_state_order_free_commutativity_100_writers():
    """Shuffling writes from 100 concurrent agents produces identical O(1) primal state (G, H) and readout."""
    torch.manual_seed(29)
    n_writes = 400  # e.g. 100 writers x 4 tokens at the same tick
    addr = torch.randn(n_writes, 256, dtype=torch.float32)
    gates = torch.sigmoid(torch.randn(n_writes, dtype=torch.float32))
    values = torch.randn(n_writes, VALUE_WIDTH, dtype=torch.float32)

    g1, m1 = taylor_primal_moments(addr, gates, values, chunk_size=64)
    w1, n1 = taylor_primal_solve(g1, m1)

    perm = torch.randperm(n_writes)
    g2, m2 = taylor_primal_moments(addr[perm], gates[perm], values[perm], chunk_size=97)
    w2, n2 = taylor_primal_solve(g2, m2)

    assert g1.shape == (TAYLOR_FEATURE_WIDTH, TAYLOR_FEATURE_WIDTH)
    assert m1.shape == (TAYLOR_FEATURE_WIDTH, VALUE_WIDTH)
    torch.testing.assert_close(g2, g1, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(m2, m1, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(w2, w1, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(n2, n1, atol=1e-10, rtol=1e-10)


def test_taylor_runner_end_to_end_dual_vs_primal_and_param_count():
    host = _tiny_gemma()
    tok = _DummyTokenizer()

    ref = CapacityP4Runner(host, tok, read_floor=0.10, write_gate_start=0.10, port_capacity=T4_PORT_CAPACITY)
    torch.manual_seed(101)
    runner = TaylorPrimalP4Runner(host, tok, read_floor=0.10, write_gate_start=0.10)
    runner.truncated_board = True
    runner.solve_on_read = True
    runner.spd_solve = True
    runner.fused_board = "function"
    runner.gram_reuse = True

    # Exact parameter parity with native CapacityP4Runner
    assert runner.geometry()["trainable_parameters"] == ref.geometry()["trainable_parameters"]
    assert runner.geometry()["key_coordinates_per_depth"] == TAYLOR_FEATURE_WIDTH

    streams = (
        Stream((1, 4, 5, 6, 7, 8), (0, 1, 2, 3, 4, 5)),
        Stream((1, 9, 10, 11, 12), (2, 3, 4, 5, 6)),
        Stream((1, 13, 14, 15, 16, 17, 18), (1, 2, 3, 4, 5, 6, 7)),
    )
    jobs = (_DummyJob(0, "ab"), _DummyJob(1, "c"))
    examples = [(streams, jobs)]

    # 1. Training batch_loss + gradients: fast TaylorSolvedBoard vs explicit primal
    runner.force_primal = False
    loss_dual = runner.batch_loss(examples, output_limit=8)
    loss_dual.backward()
    grads_dual = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    for p in runner.parameters():
        p.grad = None
    runner.force_primal = True
    loss_primal = runner.batch_loss(examples, output_limit=8)
    loss_primal.backward()
    grads_primal = {n: p.grad.clone() for n, p in runner.named_parameters() if p.requires_grad}

    torch.testing.assert_close(loss_dual, loss_primal, atol=1e-5, rtol=1e-5)
    for name in grads_dual:
        # 16-layer FP32 host backward amplifies 1e-7 FP32 cast differences by ~1/ridge (~1e3); FP64 parity is checked above.
        torch.testing.assert_close(grads_dual[name], grads_primal[name], atol=1e-3, rtol=2e-2)

    # 2. Inference logits & cached_decode: dual vs primal + ZERO (state=None)
    runner.eval()
    finish = runner.finish(streams)
    state = runner.state(streams[1:], finish=finish)
    ticks = (*streams[0].ticks[:-1], finish)

    runner.force_primal = False
    with torch.no_grad():
        logits_dual = runner.logits(streams[0].ids, ticks, state)
        dec_dual = runner.cached_decode([(streams[0], finish, state), (streams[1], finish, state)], output_limit=4)
        dec_zero = runner.cached_decode([(streams[0], finish, None), (streams[1], finish, None)], output_limit=4)

    runner.force_primal = True
    with torch.no_grad():
        logits_primal = runner.logits(streams[0].ids, ticks, state)
        dec_primal = runner.cached_decode([(streams[0], finish, state), (streams[1], finish, state)], output_limit=4)

    torch.testing.assert_close(logits_dual, logits_primal, atol=1e-5, rtol=1e-5)
    assert dec_dual == dec_primal
    assert len(dec_zero) == 2
