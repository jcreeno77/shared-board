"""Evaluate a saved shared-board checkpoint across real, zero, donor, swap, and ablation controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer, Gemma3ForCausalLM

from shared_board.data.p4_realistic_eval import evaluate, load_bank

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import PRESETS, build_runner, set_adapter_train_mode


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a shared-board checkpoint with swap and ablation controls.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--donor-bank", type=Path, default=None, help="Optional bank for donor boards (defaults to --bank).")
    p.add_argument("--model-id", default=None, help="Override Hugging Face model ID stored in checkpoint.")
    p.add_argument("--preset", choices=tuple(PRESETS), default=None, help="Override preset stored in checkpoint.")
    p.add_argument("--limit", type=int, default=64, help="Max episodes to evaluate (0 = all).")
    p.add_argument("--seed", type=int, default=26112602)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_id = args.model_id or saved.get("model_id", "google/gemma-3-270m")
    preset = args.preset or saved.get("preset", "m3")
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = Gemma3ForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    base_model.eval()
    for param in base_model.parameters():
        param.requires_grad_(False)

    runner = build_runner(base_model, tokenizer, preset=preset, fp32_chol_ir=True, fp32_ir_residual_fp64=False).to(device)
    runner.load_state_dict(saved["modules"], strict=False)
    set_adapter_train_mode(runner, False)
    runner.floor = 0.0

    bank = list(load_bank(args.bank))
    eval_slice = bank[: args.limit] if args.limit > 0 else bank
    donor_pool = list(load_bank(args.donor_bank)) if args.donor_bank else bank
    donors = random.Random(args.seed).sample(donor_pool, min(256, len(donor_pool)))

    res = evaluate(
        runner, eval_slice, donors=donors, split="eval", update=int(saved.get("update", 0)),
        seed=args.seed, output_limit=23, swap_pool=bank, batched=True, cached=True,
        episode_chunk_size=4, cached_forward_size=16,
    )
    print(json.dumps(res["fits"], indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2))
        print(f"Wrote full results to {args.out}")


if __name__ == "__main__":
    main()
