"""Train a fresh whole-row continuation GPT, reusing CA training utilities."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ca.fullrow import FullRowStream, validation_examples
from ca.splits import load_manifest
from ca.training import _load_config, _set_seed, _evaluate_examples, _save_checkpoint, _write_jsonl, low_ce_streak, stream_optimizer_step


def build_model(sequence_len, device, layers=6, embd=384, heads=6):
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=sequence_len, vocab_size=3, n_layer=layers, n_embd=embd, n_head=heads, n_kv_head=heads, window_pattern="L")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    return model


def train(args):
    _set_seed(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    stream = FullRowStream(manifest["train_rules"], args.lengths, args.seed + 1)
    validation = validation_examples(manifest, args.lengths, args.validation_seeds_per_rule)
    model = build_model(64 * max(args.lengths), device, args.layers, args.embd, args.heads)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(.9, .95))
    def schedule(step):
        if step < args.warmup_steps:
            return max(step, 1) / args.warmup_steps
        progress = min(1., (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return (args.min_lr + .5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))) / args.lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    root = Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    args.low_ce_streak = 0
    best_val = float("inf")
    effective_batch = args.grad_accum * args.micro_batch_size
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    def save(name, step):
        _save_checkpoint(root / name, model=model, optimizer=optimizer, scheduler=scheduler, step=step, best_val=best_val, no_improve=0, args=args, stream=stream)
    (root / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    started = time.perf_counter()
    reason = "step_limit"
    model.train()
    for step in range(1, args.steps + 1):
        tick = time.perf_counter()
        state = stream.state_dict()
        optimizer.zero_grad(set_to_none=True)
        while True:
            try:
                loss, lengths = stream_optimizer_step(model, stream, device=device, samples_per_step=effective_batch, micro_batch_size=args.micro_batch_size)
                break
            except torch.cuda.OutOfMemoryError:
                if args.micro_batch_size == 1:
                    raise
                optimizer.zero_grad(set_to_none=True)
                stream.load_state_dict(state)
                args.micro_batch_size //= 2
                args.grad_accum = effective_batch // args.micro_batch_size
                torch.cuda.empty_cache()
                print(json.dumps({"oom_micro_batch_size": args.micro_batch_size}), flush=True)
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training CE")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        scheduler.step()
        elapsed = time.perf_counter() - tick
        tokens = sum(64 * length for length in lengths)
        flops = sum(6 * model.num_matmul_params() * (64*t) + args.layers*6*args.embd*(64*t)*(64*t+1) for t in lengths)
        record = {"step": step, "loss": loss, "lr": scheduler.get_last_lr()[0], "step_elapsed_s": elapsed, "elapsed_s": time.perf_counter()-started,
            "tokens_per_step": tokens, "supervised_tokens_per_step": sum(64*(t-2) for t in lengths), "tokens_per_s": tokens/elapsed,
            "estimated_train_flops": flops, "mfu": flops/elapsed/165.2e12, "samples_per_step": effective_batch,
            "stream_draws": stream.draws, "stream_accepted": stream.accepted, "stream_length_counts": dict(stream.length_counts),
            "micro_batch_size": args.micro_batch_size}
        if device.type == "cuda":
            record["max_memory_mb"] = torch.cuda.max_memory_allocated()/2**20
        if step % args.eval_every == 0:
            value, by_length = _evaluate_examples(model, validation, device)
            args.low_ce_streak = low_ce_streak(args.low_ce_streak, value, args.ce_threshold)
            record.update(val_loss=value, val_loss_by_length=by_length, low_ce_streak=args.low_ce_streak)
            if value < best_val:
                best_val = value
                save("best.pt", step)
        _write_jsonl(root / "metrics.jsonl", record)
        if step == 1 or step % 10 == 0:
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0:
            save("latest.pt", step)
        if args.low_ce_streak >= args.ce_consecutive:
            reason = "ce_target"
            break
        if time.perf_counter() - started >= args.max_hours*3600:
            reason = "time_limit"
            break
    if not (root / "best.pt").exists():
        best_val, _ = _evaluate_examples(model, validation, device)
        save("best.pt", step)
    save("latest.pt", step)
    (root / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    summary = {"stop_reason": reason, "step": step, "best_val_ce": best_val, "low_ce_streak": args.low_ce_streak,
        "ce_target_reached": reason=="ce_target", "elapsed_s": time.perf_counter()-started, "samples": stream.accepted}
    (root / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/ca_fullrow_baseline.toml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    values = _load_config(args.config)
    for key, value in values.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    args.task = "fullrow_continuation"
    args.prompt_rows = 2
    args.boundary = "periodic"
    train(args)


if __name__ == "__main__":
    main()
