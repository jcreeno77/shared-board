# Engineering Notes: What Worked, What Broke, and Where We Stopped

Practical lessons from training a fixed-size, commutative shared-state board wired directly into the hidden states of frozen `google/gemma-3-270m` (18 layers, 640 hidden width).

## 1. Early Failure Modes We Resolved

### Zero-initialized residual gates deadlock when both sides start random
Standard adapter recipes (ReZero, Flamingo, LLaMA-Adapter) initialize residual gates at `0` so the pretrained backbone starts untouched. When *both* the writer and reader start untrained, a zero read gate blocks all gradient to the writer while the gate's own gradient flips sign randomly each batch. Training stays flat at the no-memory baseline.
- **Fix:** Start write and read gates slightly open (`0.10`), and anneal the read floor (`0.10 -> 0.0` over the first 200 warmup updates) so evaluation runs with no artificial floor.

### Unnormalized frozen-host activations saturate contextual gates
Frozen Gemma hidden states reached RMS values around `680–730` at answer positions, pinning contextual sigmoid read gates shut (logits around `-20`).
- **Fix:** RMS-normalize every gate input coming out of the frozen host before feeding it to learned gates or projections.

### Unit-RMS read normalization amplifies noise on out-of-domain tasks
Normalizing retrieved values to unit RMS meant even a tiny, irrelevant read entered the frozen model at full amplitude, hurting zero-shot cross-entropy on an unseen task (Chess traces) by `+0.8329` nats.
- **Fix:** Replace unit-RMS with a smooth amplitude limiter `v / sqrt(mean(v^2) + tau^2)` (`tau = 2.0`), which eliminated the out-of-domain penalty (`-0.0018` nats, statistically tied with bare Gemma) while preserving an **exact empty-board guarantee**: when the shared state is zero, every read site adds bitwise `0.0`, leaving a solo agent identical to untouched Gemma.

### Lower-precision shared boards silently lose multi-agent writes
Storing the shared state in `BF16` lost aggregate writes in 18/40 precision cases, and `FP16` produced non-finite values in 8/40 cases under repeated updates.
- **Fix:** Keep the board matrices $(G, H)$ and ridge solve in `FP64` (or `FP32` Cholesky + iterative refinement with `FP64` residuals in `p4_variant_fp32_ir.py`).

### Cross-talk in fixed `O(1)` memory without write-order dependence
- Naive linear-attention outer-product sums (`H = sum g k v^T`, Mamba-2 style) blur overlapping keys.
- Sequential delta rules (DeltaNet) cancel overlap but are **non-commutative** — write order changes the final state, breaking parallel 100-agent merges.
- Exact dual kernel ridge solves scale as `O(w^2)` memory and `O(w^3)` compute in write count `w`.
- **Fix:** A deterministic 2nd-order **centered multipole Block-Taylor feature map** (16 heads, `D = 2,432` features / `2,416` full-rank directions per depth) accumulated purely additively into fixed-size primal boards `G` and `H` (`49.8 MB/depth` in `FP64`). Two teams merge memories in any order by adding `G_1 + G_2` and `H_1 + H_2`. The centered multipole kernel also avoids the antipodal sign-rebound of naive squared kernels (`(-k)^2 = k^2`).

### Boilerplate collisions and frozen-host continuation priors
Every token writes to the board, and most tokens in natural text are filler. Boilerplate keys polluted `G` and pulled back noisy neighbors; meanwhile, on multi-token answers (`len >= 3`), frozen Gemma's untouched continuation and EOS priors overrode narrow-margin reads.
- **Fix:**
  1. **Null anchors (`null_anchor_gate`):** Decouple the write gate `g_t` (which claims an address in `G`) from the value gate `c_t` (which scales the payload in `H`). Useful tokens keep both high; irrelevant tokens keep both low; boilerplate tokens claim their address in `G` with `c_t ≈ 0` ("silence"), actively whitening out future filler queries.
  2. **LoReFT-style full-width read expansion + match-gated `"post"` subspace erasure:** Project reads across all 640 hidden dimensions and let confident board matches gently erase conflicting frozen-host directions at the final layer, lifting held-out passage accuracy from `90.72%` to **`96.28%`** (`96.27%` swap-following across 14,298 swapped pairs).

## 2. Three Hard Walls That Made Us Pause This Line

1. **Rank-ceiling saturation at large `N`:** Fixed `O(1)` bytes solve storage scaling, not interference scaling. Once unfiltered writes cross the board's `2,416` independent directions (`~2,250` writes at `N=32`, `~6,660` writes at `N=100`), the linear system becomes overdetermined and exact cancellation breaks down. Sweeping admitted distractor writes at fixed `N=32` (`2,087 -> 512 -> 0`) directly restored accuracy (`0/8 -> 2/8 -> 4/8`). See [`docs/results/03-write-load-saturation.md`](results/03-write-load-saturation.md).
2. **Self-memory shortcut and gate saturation on real coding traces:** Under next-token loss on 7-agent coding traces with a 256-token local window, the write gate saturated wide open (`0.987` mean across noisy tool logs and edits alike), and deleting all teammates' writes *improved* accuracy (`76.66%` vs `71.42%` on Drag-Trials; `70.08%` vs `67.04%` on Go). Two training games also overfit badly when tested zero-shot on Chess (`+0.688` nats worse). See [`docs/results/04-work-trace-self-memory-ablation.md`](results/04-work-trace-self-memory-ablation.md).
3. **Compute & black-box reality:** Breaking out of narrow-task overfitting and moving into multi-agent RL requires far more diverse data and compute than our budget supports — and today's strongest coding agents are black-box APIs whose hidden states are inaccessible anyway.

The lasting takeaway: **the hard problem is the filter** — deciding what is worth sharing, suppressing stale/boilerplate writes, and knowing when to stay silent.
