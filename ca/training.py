"""Optimization, validation and checkpoint helpers for whole-row training."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ca.fullrow import FullRowStream


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the eager module when torch.compile wrapped the model."""
    return getattr(model, "_orig_mod", model)


def _stream_microbatches(
    stream: FullRowStream,
    *,
    sample_count: int,
    micro_batch_size: int,
) -> list[list[dict[str, torch.Tensor | int | np.ndarray]]]:
    """Draw samples in sampler order, then bucket equal lengths for batching."""
    samples = [stream.sample() for _ in range(sample_count)]
    if micro_batch_size <= 1:
        return [[sample] for sample in samples]
    buckets: dict[int, list[dict[str, torch.Tensor | int | np.ndarray]]] = {}
    for sample in samples:
        buckets.setdefault(int(sample["time"]), []).append(sample)
    microbatches: list[list[dict[str, torch.Tensor | int | np.ndarray]]] = []
    for length in sorted(buckets):
        bucket = buckets[length]
        for start in range(0, len(bucket), micro_batch_size):
            microbatches.append(bucket[start : start + micro_batch_size])
    return microbatches


def stream_optimizer_step(
    model: torch.nn.Module,
    stream: FullRowStream,
    *,
    device: torch.device,
    samples_per_step: int,
    micro_batch_size: int,
) -> tuple[float, list[int]]:
    """Run one optimizer-step worth of stream samples and return loss/lengths."""
    microbatches = _stream_microbatches(
        stream,
        sample_count=samples_per_step,
        micro_batch_size=micro_batch_size,
    )
    loss_value = 0.0
    lengths: list[int] = []
    for microbatch in microbatches:
        inputs = torch.stack([sample["input_ids"] for sample in microbatch]).to(device, non_blocking=True)
        targets = torch.stack([sample["targets"] for sample in microbatch]).to(device, non_blocking=True)
        # The model loss is a mean over valid tokens. Equal-length samples in
        # a microbatch therefore need this sample-count weight to preserve
        # equal weighting across the full effective batch.
        loss = model(inputs, targets=targets) * (len(microbatch) / samples_per_step)
        loss.backward()
        loss_value += float(loss.detach().cpu())
        lengths.extend(int(sample["time"]) for sample in microbatch)
    return loss_value, lengths


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    import tomllib

    with path.open("rb") as handle:
        data = tomllib.load(handle)
    data = dict(data)
    if "learning_rate" in data and "lr" not in data:
        data["lr"] = data["learning_rate"]
    return data


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def low_ce_streak(previous: int, value: float, threshold: float) -> int:
    return previous + 1 if value < threshold else 0


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _evaluate_examples(
    model: torch.nn.Module,
    examples: list[dict[str, torch.Tensor | int | np.ndarray]],
    device: torch.device,
) -> tuple[float, dict[int, float]]:
    """Evaluate a fixed mixed-length validation set one sample at a time."""
    model.eval()
    by_length: dict[int, list[float]] = {}
    with torch.inference_mode():
        for example in examples:
            inputs = example["input_ids"].unsqueeze(0).to(device, non_blocking=True)
            targets = example["targets"].unsqueeze(0).to(device, non_blocking=True)
            value = float(model(inputs, targets=targets).detach().cpu())
            if not math.isfinite(value):
                raise RuntimeError("non-finite validation cross entropy")
            by_length.setdefault(int(example["time"]), []).append(value)
    model.train()
    length_means = {length: float(np.mean(values)) for length, values in by_length.items()}
    return float(np.mean(list(length_means.values()))), length_means


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val: float,
    no_improve: int,
    args: argparse.Namespace,
    stream: FullRowStream | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": _unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "best_val": best_val,
        "no_improve": no_improve,
        "config": vars(args),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "stream": stream.state_dict() if stream is not None else None,
        "low_ce_streak": getattr(args, "low_ce_streak", 0),
    }
    torch.save(state, path)
