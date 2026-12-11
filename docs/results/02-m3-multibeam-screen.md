# Result 02 — M3 Multibeam (`vw256 + P3`) 1,500-Update Screen

- **Architecture:** `VariantTaylorP4Runner(..., kernel_mode="multipole", null_anchor_gate=True, loreft_screen1=True, singleton_fix=True, screen3_multitoken=True, value_width=256, p3_qo_multibeam=True)` (`--preset m3` in `scripts/train.py`)
- **What M3 added over Result 01:**
  1. `value_width = 256` (doubling payload width while keeping the fixed `O(1)` primal board structure).
  2. Content-weighted `v_rms` (`singleton_fix=True`) to eliminate peer-count dependence.
  3. Multi-scale depth-0 causal EMA + split-band Vernier phase-lock heads for multi-token continuations (`screen3_multitoken=True`).
  4. KV-clean, board-conditioned `delta-q / delta-o` boundary attention hooks on frozen Gemma layers `(0, 1, 14, 15, 16, 17)` plus dual-beam (`B = 2`) parallel board queries with zero extra Cholesky solves (`p3_qo_multibeam=True`).
- **Setup:** Single seed (`26112602`), `1,500` updates (`64` episodes/update, single NVIDIA H100, median `2.112 s/update`).

## DEV & C8 Probe Progression

| Update | C8 `REAL` | C8 `both` | C8 `del_oth` | C8 `SINGLETON` | DEV `REAL` | DEV `both` | DEV `del_oth` | DEV `SINGLETON` | DEV `len=2` | DEV `len>=3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u300` | 72.62% | 51.19% | 91.27% | 90.87% | 72.85% | 53.52% | 92.19% | 90.82% | 87.96% | 68.81% |
| `u600` | 91.67% | 83.73% | 96.43% | 96.43% | 89.84% | 79.69% | 95.70% | 95.70% | 98.15% | 87.62% |
| `u900` | 94.25% | 89.68% | 96.63% | 96.63% | 95.31% | 90.62% | 97.85% | 97.66% | **100.00%** | 94.06% |
| `u1200` | 97.02% | 94.05% | 98.61% | 98.61% | **96.09%** | **92.19%** | 97.27% | 97.27% | 99.07% | **95.30%** |
| `u1500` | **97.62%** | **95.63%** | **99.80%** | **99.80%** | **95.90%** | **91.80%** | 96.88% | **96.48%** | **100.00%** | 94.80% |

- **Negative controls at `u1500`:** `ZERO = 0.00%`, `PRIVATE = 0.00%`, `DELETE-OWN = 0.00%`, `DEV DONOR = 0.00%` (`C8 DONOR = 0.20%`).
- **Key gains:** Restored `SINGLETON` from `67.66%` to **`96.48%` DEV / `99.80%` C8**, cut the cross-peer interference gap (`del_oth - real`) on DEV down to **`0.98 pp`**, and matched earlier `u1500` baselines 600 updates sooner (`u900`).
- **Scope:** Single-seed `u1500` development screen (no full 14,325-episode terminal TEST was run on M3 before pausing the Gemma line).
