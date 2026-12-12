# shared-board

**Commutative MesaNet + Block-Taylor multipole shared-state memory for frozen multi-agent language models.**

This repository accompanies our blog post [**Fluid Shared Memory for Agents**](https://keeno.dev/blog/fluid-shared-memory/) on training a shared hidden-state memory layer ("board") wired directly into frozen copies of `google/gemma-3-270m`. Multiple isolated agents write key–value traces into a fixed-size, order-free 2D board on every token prediction and read teammates' facts directly back into their own hidden layers — with zero text messages exchanged.

We are putting a pin in hidden-state training on small open models and moving these filtering lessons to black-box frontier swarms. Everything here — model code, a standalone differentiable `SharedBoard` API, sample split-evidence datasets and Wikipedia bank builders, and full experiment results — is open-sourced under the MIT license so others can inspect the math, build on the board in their own architectures, reproduce the split-evidence benchmark, and see both what worked and the walls we hit.

<p align="center">
  <img src="docs/assets/poster-swap.jpg" alt="Swapping the shared board flips the frozen agent's answer" width="760">
</p>

## Visuals & Interactive Explainers

- **Blog post:** [Fluid Shared Memory for Agents](https://keeno.dev/blog/fluid-shared-memory/)
- **Interactive architecture walkthrough:** open [`docs/diagrams/HOW-IT-WORKS.html`](docs/diagrams/HOW-IT-WORKS.html) in a browser (full equations, gate breakdown, and read/write flow).
- **2D architecture diagram:** [`docs/diagrams/m3-2d/index.html`](docs/diagrams/m3-2d/index.html) and static export [`docs/diagrams/m3-2d/m3-2d.png`](docs/diagrams/m3-2d/m3-2d.png).
- **Wrap-up videos (1080p MP4):**
  - 30-second text-free overview: [`docs/assets/shared-board-x-1080p.mp4`](docs/assets/shared-board-x-1080p.mp4) ([contact sheet](docs/assets/contact-sheet.jpg))
  - 72-second math walkthrough: [`docs/assets/shared-board-math-x-1080p.mp4`](docs/assets/shared-board-math-x-1080p.mp4)
  - 2D M3 architecture loop: [`docs/assets/m3-2d-loop-1080p.mp4`](docs/assets/m3-2d-loop-1080p.mp4)

## How It Works (in 4 Bullet Points)

1. **Frozen host, shared adapters:** Every agent runs the exact same 100%-frozen `google/gemma-3-270m` (18 layers, width 640) with a small shared trainable interface (~6.4M params, zero per-agent weights). Writes leave at layers `0, 7, 14` (of 18, indexed `0–17`); reads land before layers `0, 7, 14` and after the final layer.
2. **Commutative MesaNet + BASED multipole board:** Keys are lifted through a deterministic 2nd-order centered multipole Block-Taylor map (`16` heads, `D = 2,432` features / `2,416` independent directions per depth) and accumulated purely additively into a fixed `O(1)` primal board (`49.8 MB/depth` in FP64 — **77% smaller** than 5,120-dim Random Fourier Features at `215 MB/depth`):
   $$G = \sum_i g_i \phi(k_i)\phi(k_i)^T, \qquad H = \sum_i g_i c_i \phi(k_i)v_i^T, \qquad (G + \lambda I)\,W = H$$
   Because addition commutes, write order does not matter — 4 or 100 agents write concurrently and merge boards by adding `(G, H)`, while ridge regression cancels cross-talk across all overlapping keys simultaneously.
3. **Null anchors + LoReFT-style delivery:** Separating write gate $g_i$ from value gate $c_i$ lets boilerplate tokens claim addresses in $G$ with silence ($c_i \approx 0$) to actively whiten filler queries. Reads enter via full-640 projections, match-gated `"post"` subspace erasure, and a smooth amplitude limiter `v / sqrt(mean(v^2) + tau^2)` (`tau = 2.0`).
4. **Exact empty-board guarantee:** When the shared board is empty, every read path adds bitwise zero — a solo agent is bit-for-bit plain Gemma.

## Key Empirical Results

Full tables and caveats live in [`docs/results/`](docs/results/) and [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

| Experiment | Metric | Result | Details |
| --- | --- | --- | --- |
| **LoReFT + Null-Anchor Multipole (`u5000`)** | Held-out split-evidence passage TEST (14,325 eps) | **96.28%** remote / **92.76%** both-correct (`0.00%` empty, `0.25%` donor) | [Report 01](docs/results/01-loreft-null-anchor-test.md) |
| **Board-Swap Causal Proof** | Held-out swapped pairs (14,298 pairs) | **96.27%** followed replacement board | [Report 01](docs/results/01-loreft-null-anchor-test.md) |
| **M3 Multibeam (`vw256 + P3`, `u1500`)** | DEV screen + `SINGLETON` recovery | **95.90%** DEV / **96.48%** `SINGLETON` (`0.00%` controls) | [Report 02](docs/results/02-m3-multibeam-screen.md) |
| **Large-N Write-Load Sweep** | Fixed `N=32`, capping distractor writes `2,087 → 512 → 0` | **`0/8 → 2/8 → 4/8`** (rank-ceiling saturation isolated) | [Report 03](docs/results/03-write-load-saturation.md) |
| **7-Agent Coding Work-Trace Ablation** | Deleting all teammates' writes (`own_only` vs `real`) | **`76.66%` vs `71.42%`** (Drag-Trials), **`70.08%` vs `67.04%`** (Go); write gate saturated to `0.987` | [Report 04](docs/results/04-work-trace-self-memory-ablation.md) |

## Quickstart (CPU — Zero Downloads)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
uv sync --extra dev

# 1. Run the 5-second CPU board-mechanics demo (commutativity, ridge vs naive sum,
#    null-anchor whitening, empty-board zero guarantee, and rank-ceiling saturation):
uv run python examples/board_mechanics_demo.py

# 2. Run the CPU unit & FP64 parity test suite:
uv run pytest -q
```

## Build on `shared-board`

### 1. Drop `SharedBoard` into any PyTorch model or agent loop

`SharedBoard` (`src/shared_board/board.py`) exposes the commutative MesaNet + Block-Taylor multipole board as a standalone, fully differentiable PyTorch primitive — no Gemma model required:

```python
import torch
from shared_board import KEYS, SharedBoard

empty = SharedBoard.empty(value_dim=128)  # 49.8 MB FP64 primal board (O(1) in write count)

# Two agents write concurrently in any order (supports autograd through keys, values, and gates)
board_a = empty.write(keys_a, vals_a, write_gates=g_a, value_gates=c_a)
board_b = empty.write(keys_b, vals_b, write_gates=g_b, value_gates=c_b)

# Optional: write boilerplate tokens as null anchors (claim address in G with silence in H)
board_b = board_b.write(filler_keys, torch.ones_like(filler_vals), write_gates=g_fill, value_gates=torch.zeros_like(g_fill))

# Commutative additive merge (order-free across 2 or 100 agents)
shared = board_a + board_b  # or SharedBoard.merge([board_a, board_b, ...])

# Solve (G + lambda*I) W = H once and query many times (empty board returns bitwise zeros)
table = shared.solve()
retrieved = shared.read(queries, table=table)
```

### 2. Datasets & Training on Frozen Gemma 3 270M (GPU / Apple MPS)

Ready-to-use synthetic split-evidence banks are committed in [`data/`](data/) (`data/sample_train.jsonl`, `data/sample_dev.jsonl`; schema and scaling notes in [`data/README.md`](data/README.md)):

```bash
# Train directly on the committed sample banks:
uv run python scripts/train.py \
  --train-bank data/sample_train.jsonl \
  --dev-bank data/sample_dev.jsonl \
  --preset m3 \
  --device cuda \
  --updates 1500 \
  --output-dir runs/m3-demo

# Or generate a larger synthetic bank / stream public Wikimedia Wikipedia (20231101.en) biographies:
uv run python scripts/build_bank.py --wikipedia --episodes 2000 --seed 42 --out data/wiki_train.jsonl
uv run python scripts/build_bank.py --wikipedia --episodes 500 --seed 99 --out data/wiki_dev.jsonl

# Evaluate a saved checkpoint across real, zero, donor, swap, delete-other, and singleton controls:
uv run python scripts/eval_swap.py \
  --checkpoint runs/m3-demo/checkpoint_u001500.pt \
  --bank data/sample_dev.jsonl \
  --device cuda
```

*(Note: `google/gemma-3-270m` requires accepting Google's Gemma license on Hugging Face and logging in with `hf auth login`.)*

### 3. Open Research Problems to Pick Up

If you want to push this line further, [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) details the three main walls we hit:
1. **Selective write filtering & gate regularization:** On long coding traces, the write gate saturated to `0.987` across noisy logs and authored edits alike. Adding explicit sparsity / write-budget penalties or advantage-weighted write gates is wide open.
2. **Scaling past the 2,416-direction rank ceiling:** Fixed `O(1)` bytes solve storage scaling, not interference scaling once unfiltered writes exceed `2,416` directions (`N=32..100`). Hierarchical boards, learned eviction/decay, or sparse routing into multiple sub-boards could break that ceiling.
3. **Transfer beyond narrow tasks and frozen small models:** Training on broader multi-agent tasks (or applying the same write-filtering and cross-talk lessons to external text/tool memories for frontier black-box models).

## Repository Layout

```text
src/shared_board/
  board.py                     # Standalone differentiable SharedBoard API (write, merge, solve, read)
  ridge_primitives.py          # Core FP64 dual/ridge primitives & ResidualProjection
  p4_realistic_runner.py       # Frozen Gemma multi-depth hook runner & smooth limiter
  p4_realistic_capacity.py     # Capacity board runner & HybridDelivery
  p4_taylor_primal.py          # 2nd-order Block-Taylor O(1) primal board
  p4_taylor_variants.py        # Multipole kernel, null anchors, LoReFT read erasure, M3 multibeam
  p4_variant_fp32_ir.py        # FP32 Cholesky + iterative refinement solver (CUDA & MPS)
  p4_variant_bounded_read.py   # Bounded-workspace primal fallback for large write counts
  data/                        # Split-evidence passage generator, loader, and exact-match evaluator
data/
  README.md                    # Split-evidence JSONL schema & Wikipedia benchmark instructions
  sample_train.jsonl           # Committed 256-episode synthetic split-evidence training bank
  sample_dev.jsonl             # Committed 64-episode synthetic split-evidence dev bank
scripts/
  build_bank.py                # Synthetic or Wikimedia Wikipedia split-evidence bank builder
  train.py                     # Standalone local trainer (CUDA / MPS)
  eval_swap.py                 # Real / zero / donor / swap / ablation evaluator
examples/
  board_mechanics_demo.py      # Fast CPU demo of commutativity, cross-talk, null anchors, empty-zero, saturation
tests/
  test_shared_board_api.py     # SharedBoard API, autograd, null-anchor, and sample dataset tests
  test_p4_taylor_primal.py     # Primal/dual FP64 parity, zero-noop, and gradient tests
  test_p4_taylor_variants.py   # Multipole, null-anchor, LoReFT, singleton, and M3 multibeam tests
docs/
  ENGINEERING_NOTES.md         # Resolved early-stage failure modes & the three walls we hit
  results/                     # Curated result tables for the four key experiments
  diagrams/                    # Interactive HOW-IT-WORKS.html and 2D M3 diagram
  assets/                      # Swap poster, contact sheet, and 1080p wrap-up videos
```

## License

MIT — see [`LICENSE`](LICENSE).
