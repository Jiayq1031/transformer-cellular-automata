"""Reproducible Rule and initial-row manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MANIFEST_SEED = 20260901
DEFAULT_WIDTH = 32
DEFAULT_TRAIN_SEEDS = 32
DEFAULT_EVAL_SEEDS = 32
DEFAULT_VALIDATION_SEEDS = 512
DEFAULT_TEST_SEEDS = 512


def make_manifest(
    *,
    width: int = DEFAULT_WIDTH,
    num_train_seeds: int = DEFAULT_TRAIN_SEEDS,
    num_eval_seeds: int = DEFAULT_EVAL_SEEDS,
    rng_seed: int = DEFAULT_MANIFEST_SEED,
    boundary: str = "fixed_zero",
) -> dict[str, Any]:
    """Create a manifest without writing it to disk."""
    if width < 1 or width % 2:
        raise ValueError("width must be a positive even integer")
    if num_train_seeds < 1 or num_eval_seeds < 1:
        raise ValueError("each seed pool must be non-empty")
    rng = np.random.default_rng(rng_seed)
    if boundary not in {"fixed_zero", "periodic"}:
        raise ValueError("boundary must be 'fixed_zero' or 'periodic'")
    permutation = rng.permutation(256).tolist()
    train_rows = rng.integers(0, 2, size=(num_train_seeds, width), dtype=np.uint8)
    eval_rows = rng.integers(0, 2, size=(num_eval_seeds, width), dtype=np.uint8)
    return {
        "version": 1,
        "width": int(width),
        "rule_permutation": permutation,
        "train_rules": permutation[:200],
        "validation_rules": permutation[200:228],
        "test_rules": permutation[228:256],
        "train_seed_rows": ["".join(map(str, row.tolist())) for row in train_rows],
        "eval_seed_rows": ["".join(map(str, row.tolist())) for row in eval_rows],
        "rng": {
            "algorithm": "numpy.default_rng / PCG64",
            "seed": int(rng_seed),
            "distribution": "IID Bernoulli(0.5)",
        },
        "boundary": boundary,
    }


def make_v2_manifest(
    *,
    width: int = 64,
    num_train_seeds: int = 4096,
    num_validation_seeds: int = DEFAULT_VALIDATION_SEEDS,
    num_test_seeds: int = DEFAULT_TEST_SEEDS,
    rng_seed: int = 20260903,
) -> dict[str, Any]:
    """Create the periodic-boundary v2 manifest with isolated seed pools."""
    if width < 1 or width % 2:
        raise ValueError("width must be a positive even integer")
    if min(num_train_seeds, num_validation_seeds, num_test_seeds) < 1:
        raise ValueError("all seed pools must be non-empty")
    rng = np.random.default_rng(rng_seed)
    permutation = rng.permutation(256).tolist()
    def make_rows(count: int) -> list[str]:
        rows = rng.integers(0, 2, size=(count, width), dtype=np.uint8)
        return ["".join(map(str, row.tolist())) for row in rows]
    return {
        "version": 2,
        "width": int(width),
        "boundary": "periodic",
        "rule_permutation": permutation,
        "train_rules": permutation[:200],
        "validation_rules": permutation[200:228],
        "test_rules": permutation[228:256],
        "train_seed_rows": make_rows(num_train_seeds),
        "validation_seed_rows": make_rows(num_validation_seeds),
        "test_seed_rows": make_rows(num_test_seeds),
        "rng": {
            "algorithm": "numpy.default_rng / PCG64",
            "seed": int(rng_seed),
            "distribution": "IID Bernoulli(0.5)",
        },
    }


def save_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"width", "train_rules", "validation_rules", "test_rules", "train_seed_rows"}
    missing = required.difference(manifest)
    if missing:
        raise ValueError(f"manifest missing keys: {sorted(missing)}")
    if "eval_seed_rows" not in manifest and ("validation_seed_rows" not in manifest or "test_seed_rows" not in manifest):
        raise ValueError("manifest must provide eval_seed_rows or isolated validation/test seed pools")
    all_rules = set(manifest["train_rules"]) | set(manifest["validation_rules"]) | set(manifest["test_rules"])
    if all_rules != set(range(256)) or len(all_rules) != 256:
        raise ValueError("Rule split must contain every Rule 0..255 exactly once")
    width = int(manifest["width"])
    seed_keys = ["train_seed_rows"]
    if "eval_seed_rows" in manifest:
        seed_keys.append("eval_seed_rows")
    if "validation_seed_rows" in manifest:
        seed_keys.append("validation_seed_rows")
    if "test_seed_rows" in manifest:
        seed_keys.append("test_seed_rows")
    for key in seed_keys:
        for row in manifest[key]:
            if len(row) != width or set(row) - {"0", "1"}:
                raise ValueError(f"invalid binary seed row in {key}")
    boundary = manifest.get("boundary", "fixed_zero")
    if boundary not in {"fixed_zero", "periodic"}:
        raise ValueError(f"invalid boundary {boundary!r}")
    return manifest
