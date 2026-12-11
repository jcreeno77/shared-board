# Result 04 — 7-Agent Coding Work-Trace Ablation (Self-Memory Shortcut & Gate Saturation)

When we moved from structured split-evidence joins to real 7-agent Rust coding traces (6 workers + 1 coordinator building **Drag-Trials** and **Go**, evaluated zero-shot on held-out **Chess**) under plain next-token prediction loss with a 256-token local context window, two failure modes emerged clearly.

## 1. Deleting All Teammates' Writes *Improved* Accuracy

Scoring the `u2288` checkpoint across four paired arms (`2,000` token-level paired bootstrap replicates):
- **`real`**: all 7 agents writing to one shared board
- **`own_only`**: exact per-agent private board (all teammates' and coordinator's writes deleted)
- **`donor`**: realistic non-zero board built from held-out Chess traces
- **`reads_off`**: bare frozen `google/gemma-3-270m`

### Drag-Trials (21,038 target tokens)

| Arm | Cross-Entropy (nats) | Top-1 Accuracy |
| --- | ---: | ---: |
| `own_only` (peers deleted) | `1.1535` | **`76.66%`** |
| `real` (full 7-agent shared board) | `1.3772` | `71.42%` |
| `donor` (Chess board) | `2.6608` | `56.23%` |
| `reads_off` (bare frozen Gemma) | `2.7217` | `55.11%` |

- `real - donor`: **`+15.19 pp`** (`-1.284` nats)
- `real - own_only`: **`-5.24 pp`** (`+0.224` nats — peer writes *hurt*)

### Go (64,404 target tokens)

| Arm | Cross-Entropy (nats) | Top-1 Accuracy |
| --- | ---: | ---: |
| `own_only` (peers deleted) | `1.4427` | **`70.08%`** |
| `real` (full 7-agent shared board) | `1.5927` | `67.04%` |
| `donor` (Chess board) | `2.2199` | `60.55%` |
| `reads_off` (bare frozen Gemma) | `2.2601` | `59.76%` |

- `real - donor`: **`+6.50 pp`** (`-0.627` nats)
- `real - own_only`: **`-3.04 pp`** (`+0.150` nats — peer writes *hurt*)

## 2. Write Gate Saturated Wide Open Instead of Filtering

Measuring the learned write gate across token kinds on held-out Chess traces (`122,454` written tokens) showed that without write-gate regularization (`gate_decay = 0.0`), the gate rose monotonically from its `0.100` start to **`0.9871`** at `u2288`:

| Checkpoint | `prompt` | `worker_obs` (noisy logs) | `edit` (authored code) | `tool_call` | `all` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained (`u0`) | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| `u160` | 0.413 | 0.536 | 0.549 | 0.540 | 0.542 |
| `u788` | 0.711 | 0.968 | 0.984 | 0.962 | 0.974 |
| `u2288` | 0.785 | **0.980** | **0.997** | **0.978** | **0.987** |

Noisy tool observations (`0.980`) wrote at virtually the same strength as authored code edits (`0.997`). Meanwhile, zero-shot held-out Chess cross-entropy degraded monotonically with training (`+0.084` nats at `u288` to **`+0.688` nats worse** than bare Gemma at `u2288`).

## Takeaway

Cramming 7 agents into one fixed-size board retained `68%–75%` of private-board capacity, but under next-token prediction with a 256-token window, **100% of the in-domain gain was self-memory** (each agent recalling its own older code), while peer writes added `3–5 pp` of interference and two training games were far too narrow for zero-shot transfer.
