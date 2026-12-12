"""CPU-only demonstration of the commutative MesaNet + Block-Taylor multipole board.

Runs in seconds with zero model downloads and illustrates the five core properties
described in the blog post (https://keeno.dev/blog/fluid-shared-memory/):
  1. Commutative multi-agent merges (write order does not matter: G1 + G2 == G2 + G1).
  2. Cross-talk cancellation via ridge solve vs. naive linear-attention outer-product sum.
  3. Null-anchor boilerplate whitening (claiming filler addresses with silence).
  4. Exact empty-board identity (zero writes -> bitwise zero read).
  5. Rank-ceiling saturation when unfiltered writes exceed the board's 2,416 dimensions.
"""

from __future__ import annotations

import torch

from shared_board import KEYS, SharedBoard, multipole_features


def main() -> None:
    torch.manual_seed(0)
    value_dim = 64

    # ------------------------------------------------------------------
    # 1. Commutativity: agents write in different orders (or merge G, H)
    # ------------------------------------------------------------------
    agent_a_k = torch.randn(20, KEYS)
    agent_a_v = torch.randn(20, value_dim)
    agent_a_g = torch.full((20,), 0.8)

    agent_b_k = torch.randn(25, KEYS)
    agent_b_v = torch.randn(25, value_dim)
    agent_b_g = torch.full((25,), 0.7)

    empty = SharedBoard.empty(value_dim)

    # Order A -> B vs Order B -> A
    w_ab = empty.write(agent_a_k, agent_a_v, write_gates=agent_a_g).write(
        agent_b_k, agent_b_v, write_gates=agent_b_g
    ).solve()
    w_ba = empty.write(agent_b_k, agent_b_v, write_gates=agent_b_g).write(
        agent_a_k, agent_a_v, write_gates=agent_a_g
    ).solve()

    # Independent parallel accumulation, then additive merge (G1 + G2, H1 + H2)
    board_a = empty.write(agent_a_k, agent_a_v, write_gates=agent_a_g)
    board_b = empty.write(agent_b_k, agent_b_v, write_gates=agent_b_g)
    w_merged = (board_a + board_b).solve()

    print("1. Commutativity (order-free multi-agent merge):")
    print(f"   max |W(A,B) - W(B,A)|     = {(w_ab - w_ba).abs().max().item():.2e}")
    print(f"   max |W(A,B) - W(A)+W(B)|  = {(w_ab - w_merged).abs().max().item():.2e}")

    # ------------------------------------------------------------------
    # 2. Cross-talk cancellation: correlated keys (ridge vs naive sum)
    # ------------------------------------------------------------------
    n_facts = 64
    shared_bg = torch.randn(1, KEYS)
    # Every key shares 70% common direction (high cross-talk across agents)
    fact_k = 0.7 * shared_bg + 0.3 * torch.randn(n_facts, KEYS)
    fact_v = torch.randn(n_facts, value_dim)
    fact_v = fact_v / fact_v.norm(dim=-1, keepdim=True)

    phi = multipole_features(fact_k.double())
    # Naive linear-attention sum (no G solve)
    naive_h = phi.mT @ fact_v.double()
    naive_out = phi @ naive_h
    naive_cos = torch.nn.functional.cosine_similarity(naive_out, fact_v.double(), dim=-1).mean().item()

    # Commutative MesaNet ridge solve
    fact_board = empty.write(fact_k, fact_v)
    ridge_out = fact_board.read(fact_k)
    ridge_cos = torch.nn.functional.cosine_similarity(ridge_out, fact_v, dim=-1).mean().item()

    print("\n2. Cross-talk cancellation on 64 correlated keys (70% shared direction):")
    print(f"   Naive linear sum cosine similarity = {naive_cos:.4f}")
    print(f"   Ridge solve cosine similarity      = {ridge_cos:.4f}")

    # ------------------------------------------------------------------
    # 3. Null-anchor boilerplate whitening (write_gate=1, value_gate=0)
    # ------------------------------------------------------------------
    filler_k = 0.85 * shared_bg + 0.15 * torch.randn(16, KEYS)

    # Without null anchors: querying filler leaks nearby stored facts
    leak_without_null = fact_board.read(filler_k).norm(dim=-1).mean().item()

    # With null anchors: filler claims its address in G with value_gate=0 (silence in H)
    null_board = fact_board.write(
        filler_k,
        torch.ones(len(filler_k), value_dim),
        write_gates=torch.ones(len(filler_k)),
        value_gates=torch.zeros(len(filler_k)),
    )
    w_null = null_board.solve()
    leak_with_null = null_board.read(filler_k, table=w_null).norm(dim=-1).mean().item()
    fact_cos_with_null = torch.nn.functional.cosine_similarity(
        null_board.read(fact_k, table=w_null), fact_v, dim=-1
    ).mean().item()

    print("\n3. Null-anchor boilerplate whitening:")
    print(f"   Filler query norm WITHOUT null anchors = {leak_without_null:.4f}")
    print(f"   Filler query norm WITH null anchors    = {leak_with_null:.4f} (suppressed)")
    print(f"   Stored fact cosine WITH null anchors   = {fact_cos_with_null:.4f} (preserved)")

    # ------------------------------------------------------------------
    # 4. Exact empty-board identity (zero writes -> bitwise zero read)
    # ------------------------------------------------------------------
    empty_out = empty.read(fact_k)
    print("\n4. Exact empty-board identity:")
    print(f"   max |read(empty)| = {empty_out.abs().max().item():.1f} (bitwise zero: {bool((empty_out == 0).all())})")

    # ------------------------------------------------------------------
    # 5. Write-load saturation past the 2,416-direction rank ceiling
    # ------------------------------------------------------------------
    print(f"\n5. Write-load saturation past the {empty.rank_ceiling:,}-direction rank ceiling:")
    target_k = torch.randn(32, KEYS)
    target_v = torch.randn(32, value_dim)
    target_v = target_v / target_v.norm(dim=-1, keepdim=True)

    for n_distractors in (0, 500, 1500, 2500, 4000):
        board_n = empty.write(target_k, target_v)
        if n_distractors:
            dk = torch.randn(n_distractors, KEYS)
            dv = torch.randn(n_distractors, value_dim)
            dv = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            board_n = board_n.write(dk, dv)
        cos = torch.nn.functional.cosine_similarity(board_n.read(target_k), target_v, dim=-1).mean().item()
        print(f"   total writes = {board_n.write_count:4d}  ->  target recall cosine = {cos:.4f}")


if __name__ == "__main__":
    main()
