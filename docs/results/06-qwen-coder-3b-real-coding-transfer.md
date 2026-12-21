# Result 06 — `TokenSlotBank` on `Qwen2.5-Coder-3B-Instruct`: Real-Coding Causal Gate, Abstention Failure & Zero-Shot Pytest A/B

To test whether `TokenSlotBank` transfers from proper-noun biography recall on `gemma-3-270m` to real multi-agent software engineering, we mounted dynamic-depth `TokenSlotBank` (`depths = (0, 18, 31)`, `2,048` FP16 slots = **`27.02 MiB`**, `7,502,054` trainable FP32 params, low-rank ZCA key whitening `whiten_rank = 192`, `100%` causal-turn writer gradients, pure next-token CE) onto frozen **`Qwen/Qwen2.5-Coder-3B-Instruct`** (`d_model = 2048`, 36 layers, FP16) on a single NVIDIA T4 GPU (single-seed run, `seed = 0`, 400 steps, `9.87 GiB` peak VRAM, `0.000` slot overflow).

**Honest verdict:** Stage-1 causal write-read margin **passed** (`+33.2 pp` validation, `+37.7 pp` unseen-repo OOD), **but** the run missed its preregistered key-rank bar (`min_rank_ratio_G = 0.0655` val / `0.0934` OOD vs. `0.15`), **failed clean-negative abstention** (`100%` false-positive rate on validation, `92.9%` OOD), and produced **zero lift on Stage-2 executable Python `pytest` patches** (`1/5 = 20%`, tied with empty and donor boards).

## 1. Stage-1 Causal Gate (Multi-Agent Code Contract Rollouts, Step 400, Single-Seed)

Trained on `2,190` multi-agent coding contract-change rollouts (`1,660` positive, `530` clean negatives expecting `"NONE"`) and evaluated on 64-row stratified slices from validation (`418` rows) and strictly unseen repositories (`ood_transfer`, `358` rows):

| Run / Split | `REAL` F1 (`exact` / `sym`) | `ZERO` F1 | `DONOR` F1 | `STALE` F1 | Causal Margin (`>= +0.15`) | `REAL` `neg_fp_rate` (Silence Obj.) | `min_rank_ratio_G` (`>= 0.15`, `N=100`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (no ZCA / partial writer grad) | `0.0803` (`0.0213` / `0.0794`) | `0.0536` | `0.0946` | `0.0576` | `-0.0143` (FAIL) | `0.2941` | `0.0355` (MISS) |
| **With ZCA + full writer grad `val` (single-seed)** | **`0.7104`** (`0.2128` / `0.7272`) | `0.0536` | `0.3789` | `0.0772` | **`+0.3315` (PASS)** | **`1.0000`** (`17/17`, **FAIL**) | `0.0655` (`18.9 / 12.6 / 24.9`, **MISS**) |
| **With ZCA + full writer grad `ood_transfer` (unseen repos)** | **`0.6747`** (`0.1600` / `0.6649`) | `0.0538` | `0.2982` | `0.0632` | **`+0.3765` (PASS)** | **`0.9286`** (**FAIL**) | `0.0934` (`37.0 / 17.9 / 61.8`, **MISS**) |

### Scaling Across `N = 4..100` Agents (`pos_token_f1`, Single-Seed)

| `N` Agents | `val` `REAL` | `val` `DONOR` | `val` Margin | `ood_transfer` `REAL` | `ood_transfer` `DONOR` | `ood_transfer` Margin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4` | `0.6638` | `0.4261` | `+0.2377` | `0.7359` | `0.2897` | `+0.4462` |
| `8` | `0.7662` | `0.4820` | `+0.2842` | `0.6313` | `0.2109` | `+0.4204` |
| `16` | `0.8046` | `0.4294` | `+0.3752` | `0.6548` | `0.2769` | `+0.3779` |
| `32` | `0.6344` | `0.2810` | `+0.3534` | `0.6931` | `0.3169` | `+0.3762` |
| `64` | `0.6693` | `0.2948` | `+0.3745` | `0.4814` | `0.3929` | `+0.0885` (MISS < `+0.15`) |
| `100` | `0.7123` | `0.3351` | `+0.3772` | `0.7565` | `0.3500` | `+0.4065` |

## 2. Stage-2 Zero-Shot Executable `pytest` A/B (5 Multi-File Python Dev Tasks)

Evaluated zero-shot from the step-400 Stage-1 checkpoint on 5 executable multi-file Python patch tasks (`2` single-file, `3` cross-file hub-and-spoke) with `K ∈ {0, 15, 63}` distractor peers:

| Arm | `K=0` Pass (Cross-File) | `K=15` Pass (Cross-File) | `K=63` Pass (Cross-File) | Mean Prompt Tokens (`K=0 / 15 / 63`) | Mean Latency ms (`K=0 / 15 / 63`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `ZERO` (empty board) | `1/5` (`20%`, `0/3`) | `1/5` (`20%`, `0/3`) | `1/5` (`20%`, `0/3`) | `463.9 / 463.9 / 463.9` | `36,378 / 37,305 / 37,505` |
| `DONOR` (wrong team) | `1/5` (`20%`, `0/3`) | `1/5` (`20%`, `0/3`) | `1/5` (`20%`, `0/3`) | `463.9 / 463.9 / 463.9` | `37,219 / 38,900 / 38,429` |
| **`REAL` (`TokenSlotBank`)** | **`1/5` (`20%`, `0/3`)** | **`1/5` (`20%`, `0/3`)** | **`1/5` (`20%`, `0/3`)** | **`463.9 / 463.9 / 463.9` (`O(1)`)** | `41,510 / 45,677 / 47,702` |
| `FULL_PROMPT` (text baseline) | `4/5` (`80%`, `2/3`) | `4/5` (`80%`, `2/3`) | `1/5` (`20%`, `1/3`) | `649.5 / 2,084.5 / 3,072.0` (trunc) | `36,886 / 39,979 / 55,907` |

## 3. Why It Failed to Transfer (Key Architectural Takeaway)

1. **Overfitting to verbatim proper-noun / identifier copying:** Storing raw next-token embeddings (`E[t+1]`) behind a surprisal water-filling gate excels when the task is quoting a rare surface token (cities, filenames, port numbers, or short contract strings). It does not generalize zero-shot to synthesizing executable Python edits from a teammate's raw code diff.
2. **Broken clean-negative abstention under forced-sum attention and `token_mean` CE:** Under `token_mean` loss, 2-token `"NONE"` negatives are drowned out by 20–60 token positives, and forced-sum slot attention has no hard zero-norm null sink — causing `100%` false-positive output (`17/17`) whenever no teammate wrote anything relevant.
3. **Direction going forward:** Verbatim fact lookup belongs in deterministic tools or overlays, whereas hidden-state shared memory is better suited to **low-dimensional behavioral and policy steering** with an explicit **zero-norm null sink**, trained on action compatibility or decision-fork distillation rather than proper-noun completion.
