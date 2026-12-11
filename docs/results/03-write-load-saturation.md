# Result 03 — Large-N Collapse and Causal Write-Load Sweep (`N=4 / 32 / 100`)

Keeping the board at `O(1)` bytes solves **storage** scaling, not **interference** scaling. Because our multipole feature map spans `2,416` linearly independent directions per depth (`D = 2,432` minus 16 trace constraints), once unfiltered writes approach or exceed that rank ceiling, the ridge system becomes overdetermined and exact cross-talk cancellation degrades.

## 1. Fixed-Checkpoint `N`-Scaling Diagnostic (4 Matched DEV Boards, 8 Requests per Cell)

Evaluating an `N=4`-trained `u400` checkpoint on 4 matched DEV boards with growing distractor team sizes (`N = 4, 32, 100`, using the bounded `O(1)` primal board):

| Team Size `N` | `REAL` Exact Match | `ZERO` | `DONOR` | Visible Peer Writes / Requester |
| ---: | ---: | ---: | ---: | ---: |
| 4 | **4 / 8** | 0 / 8 | 0 / 8 | 151–181 |
| 32 | **0 / 8** | 0 / 8 | 0 / 8 | 2,238–2,268 |
| 100 | **0 / 8** | 0 / 8 | 0 / 8 | 6,648–6,671 |

## 2. Causal Isolation of Write Load at Fixed `N = 32`

Holding the team size (`N = 32`), inputs, checkpoint, boards, causal clocks, and direct-primal solver completely fixed, we swept only the number of admitted distractor writes (`2,087 -> 512 -> 0`, while keeping the `151–181` base-peer writes intact):

| Admitted Distractor Writes | Total Visible Writes at Answer Deadline | `REAL` Exact Match | `ZERO` | `DONOR` |
| ---: | ---: | ---: | ---: | ---: |
| 2,087 | 2,238–2,268 | **0 / 8** | 0 / 8 | 0 / 8 |
| 512 | 663–693 | **2 / 8** | 0 / 8 | 0 / 8 |
| 0 | 151–181 | **4 / 8** | 0 / 8 | 0 / 8 |

## Takeaway

Lowering the visible write load restored exact answers monotonically (`0/8 -> 2/8 -> 4/8`) without shrinking the team or changing distractor content — directly confirming that a fixed-size commutative linear board saturates unless the writer selectively filters before writing.

*Scope: small diagnostic panel (4 DEV boards / 8 requests per cell, single `u400` checkpoint).*
