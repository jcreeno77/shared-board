"""Standalone trainer for the frozen-Gemma commutative MesaNet shared-state board."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import time

import torch
from transformers import AutoTokenizer, Gemma3ForCausalLM

from shared_board.data.p4_realistic_eval import evaluate, load_bank
from shared_board.p4_variant_fp32_ir import FP32VariantTaylorP4Runner

PRESETS = {
    "loreft-null-anchor": {
        "kernel_mode": "multipole",
        "value_width": 128,
        "null_anchor_gate": True,
        "loreft_screen1": True,
        "singleton_fix": False,
        "screen3_multitoken": False,
        "p3_qo_multibeam": False,
    },
    "m3": {
        "kernel_mode": "multipole",
        "value_width": 256,
        "null_anchor_gate": True,
        "loreft_screen1": True,
        "singleton_fix": True,
        "screen3_multitoken": True,
        "p3_qo_multibeam": True,
    },
}


def set_adapter_train_mode(runner: torch.nn.Module, training: bool) -> None:
    """Toggle training mode on learned board adapters while keeping frozen Gemma in eval()."""
    runner.training = training
    for name, module in runner.named_children():
        if name == "base":
            module.eval()
        else:
            module.train(training)


def sample_batch(train_bank, tokenizer, seed: int, update: int, batch_size: int):
    rng = random.Random(f"{seed}:{update}")
    chosen = rng.sample(train_bank, batch_size) if len(train_bank) >= batch_size else [
        rng.choice(train_bank) for _ in range(batch_size)
    ]
    examples = [
        (ex.streams(tokenizer, rng.randrange(2**32), "realistic"), ex.episode.jobs)
        for ex in chosen
    ]
    examples.sort(key=lambda item: sum(s.write_count for s in item[0]))
    return examples


def build_runner(base_model, tokenizer, *, preset: str, fp32_chol_ir: bool, fp32_ir_residual_fp64: bool):
    cfg = PRESETS[preset]
    runner = FP32VariantTaylorP4Runner(
        base_model,
        tokenizer,
        read_floor=0.10,
        write_gate_start=0.10,
        kernel_mode=cfg["kernel_mode"],
        value_width=cfg["value_width"],
        null_anchor_gate=cfg["null_anchor_gate"],
        loreft_screen1=cfg["loreft_screen1"],
        singleton_fix=cfg["singleton_fix"],
        screen3_multitoken=cfg["screen3_multitoken"],
        p3_qo_multibeam=cfg["p3_qo_multibeam"],
        fp32_chol_ir=fp32_chol_ir,
        fp32_ir_steps=1,
        fp32_ir_residual_fp64=fp32_ir_residual_fp64,
    )
    runner.spd_solve = True
    runner.solve_on_read = True
    runner.keep_intermediates = True
    return runner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a frozen-Gemma commutative shared-state board.")
    p.add_argument("--train-bank", type=Path, required=True, help="JSONL training bank (see scripts/build_bank.py).")
    p.add_argument("--dev-bank", type=Path, default=None, help="Optional JSONL dev bank for periodic probes.")
    p.add_argument("--model-id", default="google/gemma-3-270m", help="Hugging Face model ID or local path.")
    p.add_argument("--preset", choices=tuple(PRESETS), default="m3")
    p.add_argument("--output-dir", type=Path, default=Path("runs/shared-board"))
    p.add_argument("--resume", type=Path, default=None, help="Path to a local .pt checkpoint to resume from.")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--accum-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--probe-every", type=int, default=300)
    p.add_argument("--save-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=26112602)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--fp32-chol-ir", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fp32-ir-residual-fp64", action="store_true")
    args = p.parse_args(argv)
    if args.batch_size % args.accum_steps != 0:
        p.error("--accum-steps must divide --batch-size")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.device == "mps":
        os.environ.setdefault("REA_NO_CHECKPOINT", "1")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.preferred_linalg_library("cusolver")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    torch.manual_seed(args.seed)
    base_model = Gemma3ForCausalLM.from_pretrained(
        args.model_id, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    runner = build_runner(
        base_model,
        tokenizer,
        preset=args.preset,
        fp32_chol_ir=args.fp32_chol_ir,
        fp32_ir_residual_fp64=args.fp32_ir_residual_fp64,
    ).to(device)

    params = [p for p in runner.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    update = 0
    if args.resume is not None:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        runner.load_state_dict(saved["modules"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        update = int(saved["update"])
        print(f"Resumed from {args.resume} at u{update}", flush=True)

    train_bank = list(load_bank(args.train_bank))
    dev_bank = list(load_bank(args.dev_bank)) if args.dev_bank is not None else []
    donors = random.Random(args.seed).sample(train_bank, min(256, len(train_bank)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"

    def save_ckpt(step: int) -> Path:
        out = args.output_dir / f"checkpoint_u{step:06d}.pt"
        torch.save(
            {
                "modules": {n: p.detach().cpu() for n, p in runner.named_parameters() if p.requires_grad},
                "optimizer": optimizer.state_dict(),
                "update": step,
                "preset": args.preset,
                "model_id": args.model_id,
                "seed": args.seed,
            },
            out,
        )
        return out

    print(
        f"Training preset={args.preset} ({n_params:,} trainable params, frozen {args.model_id}) "
        f"on {device} from u{update} -> u{args.updates}",
        flush=True,
    )

    recent_dts: list[float] = []
    micro = args.batch_size // args.accum_steps
    while update < args.updates:
        set_adapter_train_mode(runner, True)
        next_u = update + 1
        batch = sample_batch(train_bank, tokenizer, args.seed, next_u, args.batch_size)

        for p in params:
            p.grad = None
        lr_now = args.lr * min(1.0, next_u / max(1, args.warmup))
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        runner.floor = 0.10 * max(0.0, 1.0 - next_u / max(1, args.warmup))

        t0 = time.perf_counter()
        losses = []
        for i in range(0, args.batch_size, micro):
            loss = runner.batch_loss(batch[i : i + micro], output_limit=23)
            (loss / args.accum_steps).backward()
            losses.append(loss.detach())
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        loss_val = float(torch.stack(losses).mean())
        update = next_u
        recent_dts.append(dt)
        if len(recent_dts) > 50:
            recent_dts.pop(0)

        with metrics_path.open("a") as f:
            f.write(json.dumps({"kind": "step", "step": update, "loss": loss_val, "grad_norm": gnorm, "s": round(dt, 3)}) + "\n")

        if update % 10 == 0 or update == args.updates:
            med = statistics.median(recent_dts)
            print(f"  [u{update}/{args.updates}] {dt:.2f}s (med {med:.2f}s) loss={loss_val:.4f} gnorm={gnorm:.3f}", flush=True)

        if dev_bank and (update % args.probe_every == 0 or update == args.updates):
            set_adapter_train_mode(runner, False)
            saved_floor = runner.floor
            runner.floor = 0.0
            res = evaluate(
                runner, dev_bank[:256], donors=donors, split="dev", update=update, seed=args.seed,
                output_limit=23, swap_pool=dev_bank, batched=True, cached=True,
                episode_chunk_size=4, cached_forward_size=16,
            )
            runner.floor = saved_floor
            fits = res["fits"]
            print(
                f"  [probe u{update}] real={fits['real']['remote']:.4f} both={fits['real']['both_correct']:.4f} "
                f"zero={fits['zero']['remote']:.4f} donor={fits['donor']['remote']:.4f} "
                f"del_oth={fits['delete-other']['remote']:.4f}",
                flush=True,
            )
            with metrics_path.open("a") as f:
                f.write(json.dumps({"kind": "probe", "step": update, "fits": fits}) + "\n")

        if update % args.save_every == 0 or update == args.updates:
            ckpt = save_ckpt(update)
            print(f"  saved {ckpt}", flush=True)


if __name__ == "__main__":
    main()
