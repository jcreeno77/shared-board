# Result 05 — `TokenSlotBank`: 10.52 MiB Causal Streaming Board up to 512 Agents & Autonomous Multi-Hop

Replacing the 74.8 MiB FP32 / 149.4 MiB FP64 ridge matrix (`M3`, 2,416 directions per depth) with a discrete token-level slot bank (`TokenSlotBank`, `src/shared_board/token_slot_bank.py`) broke the large-`N` rank-ceiling wall while shrinking board memory **7.1×** (to **10.52 MiB** BF16 across all three depths) and trainable adapter parameters **3.1×** (to **2,344,550** params on frozen `google/gemma-3-270m`).

All runs below are trained purely end-to-end with answer next-token cross-entropy only: zero auxiliary losses, zero routing labels, zero stopword/TF-IDF heuristics, zero write-side cross-token attention (`use_bidir_ctx=False`, `waterfill_window=128`), exact `0.0` empty-board bare-Gemma parity, and exact single-pass == KV-cached parity.

## 1. Architecture Summary (`10.52 MiB` BF16 Board, `2.34M` Trainable Params)

- **Fixed `O(1)` discrete slot bank:** `M = 2,048` slots × `3` depths (`0, 7, 14`), storing occupancy-weighted 4-head keys (`256`-dim BF16), lossless full-width next-token values (`d_val = 640` BF16 via identity-anchored rank-64 residual `I + B A`), and scalar occupancy (`FP32`) = `10.52 MiB` total.
- **Causal windowed Fermi-Dirac write gate:** Each token's surprise mass inside a 128-token local window is conserved by a single scalar Fermi-Dirac water level (`water_level = 8.2`), admitting ~18–20 informative tokens per agent with zero attention across peer tokens.
- **Non-destructive priority eviction (`overflow_mode = "priority_evict"`):** When the 2,048-slot bank fills past capacity, higher-priority novel writes replace the lowest-occupancy slot cleanly rather than smearing unrelated facts into the same slot.
- **Two-hop passage-tag bridge with autonomous reset:** Hop 1 routes from the query topic onto the matching agent's deterministic 192-dim chunk tag via a causal gated recurrence (`tag_reset_gate`), and Hop 2 reads the exact next-token payload from matching slots. Freezing context-blind Layer 0 (`r0_hop1=False, r0_freeze_read=True`) prevents early-layer hijacking and preserves verbatim proper-noun spelling (`exact_gold_acc == acc`).

Architecture diagram: [`docs/diagrams/slot-bank-2d/slot-bank-2d.png`](../diagrams/slot-bank-2d/slot-bank-2d.png).

## 2. Large-`N` Open-Vocabulary Split-Evidence Recall (64 Held-Out Boards, 128 Questions/Cell)

Trained strictly on dev-disjoint open-vocabulary prompts with independent opening, middle, and trailing topic layouts (`water_level = 8.2` fixed across `N = 4..128`):

| Model | Board Size | Params | Write Attention | `N=4` Standard / Buried | `N=32` Standard / Buried | `N=128` Standard / Buried | Zero / Donor (`N=128`) |
| --- | ---: | ---: | --- | :---: | :---: | :---: | :---: |
| Out-of-the-box `M3` (baseline) | 74.8 MiB FP32 | 6.4M | None | — | — | `3.1%` / — | `0%` / `0%` |
| `TokenSlotBank` (bidirectional ablation) | 12.02 MiB FP32 | 7.30M | Bidirectional | `76.6%` / `85.9%` | `78.9%` / `85.2%` | `81.2%` / `85.2%` | `0/128` / `0/128` |
| **`TokenSlotBank` (causal streaming)** | **10.52 MiB BF16** | **2.34M** | **None (100% causal)** | `74.2%` / `82.0%` | `81.2%` / `86.7%` | **`80.5%` / `83.6%`** | **`0/128` / `0/128`** |
| **`TokenSlotBank` (+multi-turn tag-reset ft)** | **10.52 MiB BF16** | **2.34M** | **None (100% causal)** | **`82.8%` / `85.9%`** | **`85.2%` / `89.8%`** | **`80.5%` / `82.8%`** | **`0/128` / `0–1/128`** |

- Both causal checkpoints achieve **100% verbatim proper-noun spelling** (`exact_gold_acc == acc` across all `N`), `0.0000` overflow at `N=128`, and `0.0002` false-merge rate.
- Every evaluation (`16`-board 3-seed, `64`-board, and `N=256`, both Standard and Buried — 12/12 total) passed strict representation checks (`min_rank_ratio_G = 0.0845–0.0973`).

## 3. Zero-Shot Scaling to `N = 256` & `N = 512`, Flat Latency, and 2,000-Token Documents

Measured zero-shot on the exact same `M = 2,048` (`10.52 MiB`) board on an Apple M4 Max (MPS), with `ZERO = 0` and `DONOR = 0` across every cell:

- **Query latency vs. full-context Gemma 3 270M:** `TokenSlotBank` stays flat at **`67.6–74.9 ms`/query** (`11.1 ms/peer` streaming write, constant `10.52 MiB` board) from `N = 4` to `N = 256`, while full-context prompting climbs to **`1,243.5 ms`** at `N = 128` (**17.4× slower**, `146.5 MiB` full-18 KV) and **`4,441.4 ms`** at `N = 256` (**59.3× slower**, `293.0 MiB` KV, `0.0%` recall past Gemma 3's 512-token local sliding window).
- **Long multi-fact documents (`500`–`2,000` tokens/peer):** Sharing one tag across an entire 2,000-token document collapses (`0.0%`) due to intra-document tag collisions; assigning one hash tag per 128-token streaming chunk holds accuracy flat at **`53.1%` (`500` tok) → `46.9%` (`1,000` tok) → `50.0%` (`2,000` tok)** and **`47.2%`** (`83.3%` mid-doc) with 3 distinct facts packed into one 1,000-token document.
- **Zero-shot `N = 256` & `N = 512` priority-eviction A/B (`16` boards):**
  - At `N = 256` (`water_level = 9.0`): causal `TokenSlotBank` hits `46.9%` standard / `65.6%` buried (`+37.5 pp` over the bidirectional ablation's `28.1%`); multi-turn fine-tuning lifts Standard to **`68.8%`** (`46.9%` buried).
  - At `N = 512` (4× past training scale on the same 2,048-slot board): the bidirectional ablation and raw host-surprisal eviction both collapse to **`0.0%`**, occupancy priority (`occ`, 0 extra bytes) survives at **`31.2%` standard / `25.0%` buried**, and learned gate-logit priority (`learned_z`, `+12 KiB`) wins all four `N = 512` slices at **`34.4%` standard / `31.2%` buried**.

## 4. Autonomous Single-Stream Tag Reset & Held-Out Codebase Two-Hop

Fine-tuning the causal checkpoint for 1,600 pure-CE steps (`29 min` on M4 Max) on causally exact 2-turn single-stream sequences plus strictly eval-disjoint synthetic codebase episodes (all 16 evaluation service names, 16 module filenames, and the entire `7000..8500` port band hard-excluded from training) produced zero regression on 64-board biographies while unlocking autonomous multi-hop chaining across 16 held-out chains (`ZERO = 0/16`, `DONOR = 0/16` in every cell):

| Held-Out 2-Hop Benchmark (`16` chains) | Base Causal (`N=4 / 32 / 128`) | + Tag-Reset FT (`N=4 / 32 / 128`) | `R14` Cosine at `N=128` |
| --- | :---: | :---: | --- |
| Bio 2-Hop: 2-Turn Chained (turn reset) | `75.0% / 75.0% / 75.0%` | **`87.5% / 87.5% / 87.5%`** | `cos_B = 0.994` |
| Bio 2-Hop: **Continuous Single-Stream (no external reset)** | `0.0% / 0.0% / 0.0%` | **`87.5% / 87.5% / 87.5%`** | `cos_A: 0.978 → 0.023`, `cos_B = 0.983` |
| Unseen Codebase: Hop-1 (`Service → exact .py`) | `0.0% / 0.0% / 0.0%` | **`100.0% / 100.0% / 100.0%`** | `cos_A = 0.915` (`100%` lock) |
| Unseen Codebase: 2-Turn Chained (`Service → File → Port`) | `0.0% / 0.0% / 0.0%` | **`68.8% / 68.8% / 62.5%`** | `cos_B = 0.899` (`100%` lock) |
| Unseen Codebase: **Continuous Single-Stream (no external reset)** | `0.0% / 0.0% / 0.0%` | **`68.8% / 75.0% / 68.8%`** | `cos_B = 0.816` |
| Unseen Codebase: Direct Latent 2-Hop (`Service → Port`, no `File`) | `0.0% / 0.0% / 0.0%` | **`18.8% / 12.5% / 12.5%`** | single-pass `R7 → R14` |

## 5. Honest Remaining Limits

1. **SentencePiece leading-space splits:** On 16-board `N = 128`, 4 of 10 remaining biography misses come from Gemma tokenizing `" Stalowa Wola"` as `[' Stal', 'owa']` inside the passage while space-free decoding asks for `['St', 'al', 'owa']` (emitting `"Stolowa"`).
2. **Held-out digit prior drift:** Remaining codebase Hop-2 port misses mostly copy the last three digits verbatim while drifting on the first digit (`9246` instead of `7246`) because the `7000–8500` port band was excluded from training.
3. **Single-pass latent vs. multi-turn chaining:** On biographies, the direct latent prompt contains Agent B's excerpts (letting `R7` match Agent B directly at `0.95` cosine); the unconfounded zero-overlap codebase benchmark shows single-pass latent chaining at `12.5%–18.8%`, whereas autonomous single-stream multi-turn chaining (`68.8%–75.0%` code, `87.5%` bio) is the reliable production mechanism.
4. **270M base host ceiling:** Frozen `gemma-3-270m` proves the memory mechanics cleanly, but moving from fact/symbol retrieval to writing executable multi-file patches requires mounting `TokenSlotBank` onto a larger coding host.
