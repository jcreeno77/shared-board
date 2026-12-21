# shared-board

**Fixed-size shared-state memory for frozen multi-agent language models — `TokenSlotBank` (10.52 MiB causal slot board up to 512 agents) and commutative MesaNet + Block-Taylor ridge boards.**

This repository accompanies our blog post [**Fluid Shared Memory for Agents**](https://keeno.dev/blog/fluid-shared-memory/) on training a shared hidden-state memory layer ("board") wired directly into frozen copies of `google/gemma-3-270m`. Multiple isolated agents write key–value traces into a fixed-size board without exchanging text messages, and read teammates' facts directly back into their own hidden layers.

Everything here — both the original commutative MesaNet + Block-Taylor `SharedBoard` (`49.8 MB/depth` FP64) and the follow-up **`TokenSlotBank` (`v8.2` / `v8.3`, `10.52 MiB` BF16 total, `2.34M` params, 100% causal streaming)** that broke the large-`N` rank ceiling up to `N = 128..512` agents and unlocked autonomous single-stream multi-hop chaining — is open-sourced under the MIT license alongside standalone CPU demos, unit tests, split-evidence datasets, and full experiment reports.

<p align="center">
  <img src="docs/diagrams/m3-2d/m3-2d.png" alt="Two frozen Gemma agents writing into and reading from one shared state" width="900">
</p>

<p align="center">
  <img src="docs/diagrams/slot-bank-2d/slot-bank-2d.png" alt="128 frozen Gemma agents streaming into a 10.52 MiB discrete slot bank with two-hop softmax retrieval and tag reset" width="900">
</p>

## Key Empirical Results

Full tables and caveats live in [`docs/results/`](docs/results/) and [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

| Experiment | Metric | Result | Details |
| --- | --- | --- | --- |
| **`TokenSlotBank v3` (`Qwen2.5-Coder-3B`, 27.02 MiB FP16, ZCA whitening)** | Real-coding `SwarmCausalDAG` Stage-1 + zero-shot `hub_suite_v2` `pytest` Stage-2 (single-seed) | Stage-1 causal margin **PASS** (`+33.2 pp` val / `+37.7 pp` OOD, `9.87 GiB` VRAM), **but** rank bar MISS (`0.066`/`0.093` vs `0.15`), clean-negative abstention **FAIL** (`100%`/`92.9%` FP), and Stage-2 `pytest` **no lift** (`1/5` vs `1/5` zero/donor, `4/5` full prompt) | [Report 06](docs/results/06-qwen-coder-3b-real-coding-transfer.md) |
| **`TokenSlotBank v8.2` (10.52 MiB BF16, 100% causal)** | 64-board open-vocab `N=128` + zero-shot `N=256/512` | **80.5%** STD / **83.6%** BUR at `N=128` (`0/128` zero/donor, 100% exact spelling); **67.6–74.9 ms** flat (`59.3×` faster than full context at `N=256`); **34.4%/31.2%** at `N=512` | [Report 05](docs/results/05-token-slot-bank-n128-to-n512.md) |
| **`TokenSlotBank v8.3` (+29m multi-turn & code ft)** | Unbroken single-stream 2-hop + unseen codebase 2-hop (`N=4..128`) | **87.5%** flat bio single-stream (`0% → 87.5%`, tag cosine `0.98 → 0.02`); **100%** unseen codebase Hop-1 filenames & **68.8%–75.0%** single-stream 2-hop; **80.5%/82.8%** 64b `N=128` (`0/128` zero) | [Report 05](docs/results/05-token-slot-bank-n128-to-n512.md) |
| **LoReFT + Null-Anchor Multipole (`u5000`)** | Held-out split-evidence passage TEST (14,325 eps) | **96.28%** remote / **92.76%** both-correct (`0.00%` empty, `0.25%` donor) | [Report 01](docs/results/01-loreft-null-anchor-test.md) |
| **Board-Swap Causal Proof** | Held-out swapped pairs (14,298 pairs) | **96.27%** followed replacement board | [Report 01](docs/results/01-loreft-null-anchor-test.md) |
| **M3 Multibeam (`vw256 + P3`, `u1500`)** | DEV screen + `SINGLETON` recovery | **95.90%** DEV / **96.48%** `SINGLETON` (`0.00%` controls) | [Report 02](docs/results/02-m3-multibeam-screen.md) |
| **Large-N Write-Load Sweep (`M3` ridge wall)** | Fixed `N=32`, capping distractor writes `2,087 → 512 → 0` | **`0/8 → 2/8 → 4/8`** (rank-ceiling saturation isolated) | [Report 03](docs/results/03-write-load-saturation.md) |
| **7-Agent Coding Work-Trace Ablation** | Deleting all teammates' writes (`own_only` vs `real`) | **`76.66%` vs `71.42%`** (Drag-Trials), **`70.08%` vs `67.04%`** (Go); write gate saturated to `0.987` | [Report 04](docs/results/04-work-trace-self-memory-ablation.md) |

## Quickstart (CPU — Zero Downloads)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
uv sync --extra dev

# 1. Run the 5-second CPU demos:
#    (a) Commutative ridge board mechanics (M3):
uv run python examples/board_mechanics_demo.py
#    (b) Causal streaming TokenSlotBank (v8.2 / v8.3, 10.52 MiB BF16, Fermi-Dirac waterfill, priority eviction, KV parity):
uv run python examples/token_slot_bank_demo.py

# 2. Run the full CPU unit & parity test suite:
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

[`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) details both the walls `TokenSlotBank` broke (selective write gating via Fermi-Dirac waterfilling, scaling past `2,416` directions to `N = 128..512`, and autonomous single-stream tag reset) and the wall we subsequently hit when transferring `TokenSlotBank v3` to `Qwen2.5-Coder-3B-Instruct` ([Report 06](docs/results/06-qwen-coder-3b-real-coding-transfer.md)). The real open problems are:
1. **Behavioral and policy steering instead of verbatim proper-noun lookup:** Surprisal-gated `E[t+1]` slots excel at recalling rare nouns and symbols, but failed to transfer zero-shot to executable multi-file code patches (`1/5` tied with empty board). Replacing raw surface-token payloads with outcome-gated behavioral transition deltas (`h_after - h_before`) trained on action compatibility or fork-token distillation is the key open problem.
2. **Hard zero-norm abstention on clean negatives:** `TokenSlotBank v3` failed to stay silent on `100%` of validation clean negatives (`17/17`). Adding a self-calibrated null sink (so unmatched queries inject exact zero) and episode-balanced negative weighting is required before any hidden-state board is safe in live swarms.
3. **Deeper single-pass latent multi-hop:** Autonomous two-turn streaming already hits `68.8%–87.5%` at `N = 128`, while unconfounded single-pass latent chaining (without emitting the intermediate symbol) is at `12.5%–18.8%`.

## Repository Layout

```text
src/shared_board/
  token_slot_bank.py           # Causal streaming TokenSlotBank v8.2/v8.3/v3 (dynamic depths, ZCA key whitening, Fermi-Dirac gate, priority eviction, tag reset)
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
  token_slot_bank_demo.py      # Fast CPU demo of TokenSlotBank (10.52 MiB, waterfilling, priority eviction, KV parity)
tests/
  test_token_slot_bank.py      # TokenSlotBank unit, empty-board parity, priority eviction, and KV-cache tag-reset tests
  test_shared_board_api.py     # SharedBoard API, autograd, null-anchor, and sample dataset tests
  test_p4_taylor_primal.py     # Primal/dual FP64 parity, zero-noop, and gradient tests
  test_p4_taylor_variants.py   # Multipole, null-anchor, LoReFT, singleton, and M3 multibeam tests
docs/
  ENGINEERING_NOTES.md         # Resolved failure modes, M3 ridge walls, and how TokenSlotBank broke them
  results/                     # Curated result tables for all six key experiments (01–06)
  diagrams/                    # Interactive explainers and 2D architecture diagrams (m3-2d, slot-bank-2d)
  assets/                      # Swap poster, contact sheet, and 1080p wrap-up videos
```

## License

MIT — see [`LICENSE`](LICENSE).
