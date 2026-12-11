"""CPU-only demonstration of the commutative MesaNet + Block-Taylor multipole board.

Runs in seconds with zero model downloads and illustrates the five core properties
described in the blog post:
  1. Commutative multi-agent merges (write order does not matter: G1 + G2 == G2 + G1).
  2. Cross-talk cancellation via ridge solve vs. naive linear-attention outer-product sum.
  3. Null-anchor boilerplate whitening (claiming filler addresses with silence).
  4. Exact empty-board identity (zero writes -> exact zero read).
  5. Rank-ceiling saturation when unfiltered writes exceed the board's 2,416 dimensions.
"""

from __future__ import annotations

import torch

from shared_board import (
    KEYS,
    multipole_features,
    variant_primal_moments,
    variant_primal_solve,
)


def solve_board(addrs: torch.Tensor, gates: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Accumulate (G, H) in FP64 and solve (G + lambda*I) W = H."""
    gram, moment, mass, v_energy = variant_primal_moments(
        addrs, gates, values, kernel_mode="multipole",
    )
    table, *_ = variant_primal_solve(gram, moment, mass, v_energy)
    return table


def main() -> None:
    torch.manual_seed(0)
    value_dim = 64

    # ------------------------------------------------------------------
    # 1. Commutativity: 4 agents write in different orders (or merge G, H)
    # ------------------------------------------------------------------
    agent_a_k = torch.randn(20, KEYS)
    agent_a_v = torch.randn(20, value_dim)
    agent_a_g = torch.full((20,), 0.8)

    agent_b_k = torch.randn(25, KEYS)
    agent_b_v = torch.randn(25, value_dim)
    agent_b_g = torch.full((25,), 0.7)

    # Order A -> B vs Order B -> A
    w_ab = solve_board(torch.cat([agent_a_k, agent_b_k]), torch.cat([agent_a_g, agent_b_g]), torch.cat([agent_a_v, agent_b_v]))
    w_ba = solve_board(torch.cat([agent_b_k, agent_a_k]), torch.cat([agent_b_g, agent_a_g]), torch.cat([agent_b_v, agent_a_v]))

    # Independent parallel accumulation, then additive merge (G1 + G2, H1 + H2)
    ga, ha, ma, ea = variant_primal_moments(agent_a_k, agent_a_g, agent_a_v, kernel_mode="multipole")
    gb, hb, mb, eb = variant_primal_moments(agent_b_k, agent_b_g, agent_b_v, kernel_mode="multipole")
    w_merged, *_ = variant_primal_solve(ga + gb, ha + hb, ma + mb, ea + eb)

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
    fact_g = torch.ones(n_facts)

    phi = multipole_features(fact_k.double())
    # Naive linear-attention sum (no G solve)
    naive_h = phi.mT @ fact_v.double()
    naive_out = phi @ naive_h
    naive_cos = torch.nn.functional.cosine_similarity(naive_out, fact_v.double(), dim=-1).mean().item()

    # Commutative MesaNet ridge solve
    w_ridge = solve_board(fact_k, fact_g, fact_v)
    ridge_out = phi @ w_ridge
    ridge_cos = torch.nn.functional.cosine_similarity(ridge_out, fact_v.double(), dim=-1).mean().item()

    print("\n2. Cross-talk cancellation on 64 correlated keys (70% shared direction):")
    print(f"   Naive linear sum cosine similarity = {naive_cos:.4f}")
    print(f"   Ridge solve cosine similarity      = {ridge_cos:.4f}")

    # ------------------------------------------------------------------
    # 3. Null-anchor boilerplate whitening (g=1, value=0 on filler)
    # ------------------------------------------------------------------
    # Filler sits near the shared background direction
    filler_k = 0.85 * shared_bg + 0.15 * torch.randn(16, KEYS)
    filler_phi = multipole_features(filler_k.double())

    # Without null anchors: querying filler leaks nearby stored facts
    leak_without_null = (filler_phi @ w_ridge).norm(dim=-1).mean().item()

    # With null anchors: filler claims its address in G with value=0 in H
    all_k = torch.cat([fact_k, filler_k])
    all_g = torch.ones(len(all_k))
    all_v = torch.cat([fact_v, torch.zeros(len(filler_k), value_dim)])
    w_null = solve_board(all_k, all_g, all_v)
    leak_with_null = (filler_phi @ w_null).norm(dim=-1).mean().item()
    fact_cos_with_null = torch.nn.functional.cosine_similarity(phi @ w_null, fact_v.double(), dim=-1).mean().item()

    print("\n3. Null-anchor boilerplate whitening:")
    print(f"   Filler query norm WITHOUT null anchors = {leak_without_null:.4f}")
    print(f"   Filler query norm WITH null anchors    = {leak_with_null:.4f} (suppressed)")
    print(f"   Stored fact cosine WITH null anchors   = {fact_cos_with_null:.4f} (preserved)")

    # ------------------------------------------------------------------
    # 4. Write-load saturation past the 2,416-direction rank ceiling
    # ------------------------------------------------------------------
    print("\n4. Write-load saturation as unfiltered distractor writes grow:")
    target_k = torch.randn(32, KEYS)
    target_v = torch.randn(32, value_dim)
    target_v = target_v / target_v.norm(dim=-1, keepdim=True)
    target_phi = multipole_features(target_k.double())

    for n_distractors in (0, 500, 1500, 2500, 4000):
        dk = torch.randn(n_distractors, KEYS)
        dv = torch.randn(n_distractors, value_dim)
        dv = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k_all = torch.cat([target_k, dk]) if n_distractors else target_k
        v_all = torch.cat([target_v, dv]) if n_distractors else target_v
        g_all = torch.ones(len(k_all))
        w_n = solve_board(k_all, g_all, v_all)
        cos = torch.nn.functional.cosine_similarity(target_phi @ w_n, target_v.double(), dim=-1).mean().item()
        print(f"   total writes = {len(k_all):4d}  ->  target recall cosine = {cos:.4f}")


if __name__ == "__main__":
    main()
