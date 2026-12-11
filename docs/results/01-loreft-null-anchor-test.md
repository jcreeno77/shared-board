# Result 01 — LoReFT + Null-Anchor Multipole Primal Board (16,287-Episode Held-Out TEST)

- **Host:** 100% frozen `google/gemma-3-270m` (18 layers, 640 hidden width)
- **Trainable interface:** `6,417,964` parameters (`2.38%` of frozen host), trained on answer cross-entropy loss alone with zero token-importance labels
- **Board geometry:** Deterministic 2nd-order centered multipole Block-Taylor feature map (`16` heads, `D = 2,432` features/depth, `VALUE_WIDTH = 128`), fixed `O(1)` **`49.8 MB/depth`** in FP64 across 4 or 100+ concurrent order-free writers
- **Training budget:** 5,000 updates (`64` episodes/update, single seed `26112602`, single NVIDIA H100)
- **Code:** `VariantTaylorP4Runner(..., kernel_mode="multipole", null_anchor_gate=True, loreft_screen1=True)` in `src/shared_board/p4_taylor_variants.py`

## Four-Way Paired Held-Out Terminal TEST (14,325 Passage Episodes + C8 + Arithmetic)

| Split / Metric | 5,120-dim RFF Dual (`O(w³)`) | Block-Taylor Primal (`O(1)`) | **LoReFT + Null-Anchor Multipole (`O(1)`)** | Delta vs Block-Taylor |
| --- | ---: | ---: | ---: | ---: |
| **Passage TEST `REAL` remote** (28,650 jobs) | 90.59% | 90.72% | **96.28%** | **+5.56 pp** (−59.9% misses) |
| **Passage TEST `both_correct`** (14,325 eps) | 82.28% | 82.65% | **92.76%** | **+10.11 pp** |
| **Passage TEST pooled answer CE** (89,702 tok) | 0.2453 | 0.2314 | **0.1158** | **2.0× lower** |
| **Passage TEST `ZERO` / `PRIVATE` / `DONOR`** | 0.00 / 0.00 / 0.25% | 0.00 / 0.00 / 0.25% | **0.00 / 0.00 / 0.25%** | clean |
| **Passage TEST `SWAP` followed** (14,298 pairs) | 90.59% | 90.72% | **96.27%** | **+5.55 pp** |
| **Passage TEST `DELETE-OWN`** | 0.0035% | 0.0000% | **0.0035%** | clean |
| **Passage TEST `DELETE-OTHER` (`both`)** | 92.18% (85.06%) | 92.36% (85.42%) | **96.88% (93.91%)** | +4.52 pp (+8.49 pp) |
| **Passage TEST `SINGLETON` (`both`)** | — | 83.33% (69.65%) | 67.66% (46.11%) | −15.67 pp *(see caveat)* |
| **C8 `REAL` remote (`both`)** (252 eps) | 89.68% (79.76%) | 91.87% (84.52%) | **99.21% (98.41%)** | +7.34 pp (+13.89 pp) |
| **C8 `SWAP` followed** (248 pairs) | — | — | **99.40%** | — |
| **Primal state per depth (FP64, 100+ agents)** | 215 MB (20×) / 5.27 GB (100×) | **49.8 MB (`O(1)`)** | **49.8 MB (`O(1)`)** | **106× smaller than 100×** |

## Accuracy by Answer Length (All 28,650 Held-Out Jobs)

| Answer length (`+EOS`) | Jobs | Baseline Block-Taylor | **LoReFT + Null-Anchor** | Gain |
| --- | ---: | ---: | ---: | ---: |
| `len = 2` (1 tok + EOS) | 7,575 | 99.04% | **99.56%** | +0.52 pp |
| `len = 3` (2 tok + EOS) | 12,716 | 92.06% | **97.29%** | +5.23 pp |
| `len = 4` (3 tok + EOS) | 6,423 | 83.43% | **93.23%** | +9.80 pp |
| `len = 5` (4 tok + EOS) | 1,376 | 74.85% | **88.15%** | +13.30 pp |
| `len = 6` (5 tok + EOS) | 292 | 70.21% | **83.22%** | +13.01 pp |
| `len = 8+` (7+ tok + EOS) | 116 | 67.24% | **83.62%** | +16.38 pp |

## Key Takeaway & Caveat

- **Causal proof of board communication:** Swapping the board while holding the requester's prompt fixed caused the agent to follow the replacement board's answer on **96.27% of 14,298 held-out pairs**, while empty boards scored **0.00%** and donor boards **0.25%**.
- **Singleton caveat:** In this variant, `SINGLETON` (all non-assigned peers removed) dropped to `67.66%` because `null_anchor_gate` relied on peer boilerplate writes to whiten `G`. Adding content-weighted `v_rms` (`singleton_fix=True` in M3, see [Result 02](02-m3-multibeam-screen.md)) restored `SINGLETON` to `96.48%` DEV / `99.80%` C8.
- **Scope:** Single-seed H100 evaluation on held-out split-evidence passage joins. Held-out arithmetic (unseen task family) remained `0.00%`.
