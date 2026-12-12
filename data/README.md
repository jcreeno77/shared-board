# Split-Evidence Datasets

This directory contains ready-to-run sample JSONL banks for the 4-agent split-evidence join benchmark, along with instructions for generating larger synthetic banks or the full Wikimedia Wikipedia benchmark used in [`docs/results/01-loreft-null-anchor-test.md`](../docs/results/01-loreft-null-anchor-test.md).

## Included Sample Banks

| File | Episodes | Seed | Purpose |
| --- | ---: | ---: | --- |
| [`sample_train.jsonl`](sample_train.jsonl) | 256 | `42` | Zero-download synthetic training bank for smoke runs and local iteration |
| [`sample_dev.jsonl`](sample_dev.jsonl) | 64 | `99` | Disjoint synthetic development bank for periodic probes and swap controls |

You can train directly on these committed banks without running `build_bank.py` first:

```bash
uv run python scripts/train.py \
  --train-bank data/sample_train.jsonl \
  --dev-bank data/sample_dev.jsonl \
  --preset m3 \
  --device cuda \
  --updates 1500 \
  --output-dir runs/m3-sample
```

## Task Structure & JSONL Schema

Each line is one 4-agent episode with two independent split-evidence jobs (`jobs` has length 2). In each job:
- A **researcher** agent sees a short biography naming one person and their birthplace.
- A **requester** agent sees excerpts naming *both* people in the episode (in randomized order) and must output the birthplace of the person assigned to its scope — never seeing either biography in text, only through the shared board.
- The 4 agent seats are randomly permuted per episode so agents cannot rely on fixed seat indices.

Each JSONL row has the fields loaded by `shared_board.data.p4_realistic_eval.load_bank`:

```json
{
  "agent_texts": ["<seat 0 text>", "<seat 1 text>", "<seat 2 text>", "<seat 3 text>"],
  "jobs": [
    {"requester": 2, "researcher": 0, "answer": "Bristol"},
    {"requester": 3, "researcher": 1, "answer": "Sendai"}
  ],
  "kind": "museum_library",
  "anchor": 0,
  "block_id": "synth-00000",
  "cluster": "synth-00000",
  "source_ids": ["synth-00000-0", "synth-00000-1"],
  "fixtures": [
    {"family": "passage", "aliases": ["Bristol"]},
    {"family": "passage", "aliases": ["Sendai"]}
  ],
  "family": "passage"
}
```

## Generating Larger or Full Wikipedia Banks

To generate a larger synthetic bank or stream the public Wikimedia Wikipedia (`wikimedia/wikipedia`, `20231101.en`) biography corpus:

```bash
# Larger synthetic split-evidence bank (zero downloads):
uv run python scripts/build_bank.py --synthetic --episodes 4096 --seed 42 --out data/train_4k.jsonl

# Full realistic Wikipedia split-evidence bank (streams from Hugging Face datasets):
uv run python scripts/build_bank.py --wikipedia --episodes 2000 --seed 42 --out data/wiki_train.jsonl
uv run python scripts/build_bank.py --wikipedia --episodes 500 --seed 99 --out data/wiki_dev.jsonl
```

To train on your own multi-agent task, write a JSONL file following the schema above (one `agent_texts` list and `jobs` list per episode) and pass it to `scripts/train.py` and `scripts/eval_swap.py`.
