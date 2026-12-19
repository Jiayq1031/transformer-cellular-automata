"""Whole-row CA continuation: two observed rows followed by generated rows."""
from __future__ import annotations

import numpy as np
import torch

from ca.automaton import evolve
from ca.fast_rollout import _new_cache

BOS = 2
VOCAB_SIZE = 3


def neighborhood_codes(rows):
    rows = np.asarray(rows, dtype=np.uint8)
    return 4 * np.roll(rows, 1, axis=-1) + 2 * rows + np.roll(rows, -1, axis=-1)


def covers_all(row):
    return np.unique(neighborhood_codes(row)).size == 8


def infer_rule(first_two):
    codes = neighborhood_codes(first_two[0])
    table = []
    for code in range(8):
        values = np.unique(first_two[1][codes == code])
        if len(values) != 1:
            return None
        table.append(int(values[0]))
    return sum(value << code for code, value in enumerate(table))


def encode(grid):
    grid = np.asarray(grid, dtype=np.uint8)
    time, width = grid.shape
    if time < 3:
        raise ValueError("Continuation needs two prompt rows and at least one target row")
    sequence = np.concatenate([np.array([BOS], dtype=np.int64), grid.reshape(-1).astype(np.int64)])
    inputs = sequence[:-1].copy()
    targets = sequence[1:].copy()
    targets[:2 * width] = -1
    return {"input_ids": inputs, "targets": targets, "sequence": sequence}


def prompt(grid):
    return np.concatenate([np.array([BOS], dtype=np.int64), np.asarray(grid[:2]).reshape(-1).astype(np.int64)])


def decode(sequence, width=64):
    sequence = np.asarray(sequence)
    if sequence[0] != BOS or (len(sequence) - 1) % width:
        raise ValueError("Invalid whole-row sequence")
    return sequence[1:].astype(np.uint8).reshape(-1, width)


def covered_rows(count, seed, width=64):
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < count:
        row = rng.integers(0, 2, size=width, dtype=np.uint8)
        if covers_all(row):
            result.append("".join(map(str, row.tolist())))
    return result


def example(rule, initial, time):
    grid = evolve(rule, initial, time, boundary="periodic")
    result = encode(grid)
    return {"input_ids": torch.from_numpy(result["input_ids"]), "targets": torch.from_numpy(result["targets"]), "time": time, "grid": grid}


class FullRowStream:
    def __init__(self, rules, lengths, seed, width=64):
        self.rules, self.lengths, self.width = list(rules), list(lengths), width
        self.rng = np.random.default_rng(seed)
        self.draws = self.accepted = 0
        self.length_counts = {length: 0 for length in lengths}

    def state_dict(self):
        return {"rng_state": self.rng.bit_generator.state, "draws": self.draws, "accepted": self.accepted, "length_counts": dict(self.length_counts)}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng_state"]
        self.draws, self.accepted = state["draws"], state["accepted"]
        self.length_counts = dict(state["length_counts"])

    def sample(self):
        time = self.lengths[int(self.rng.integers(len(self.lengths)))]
        rule = self.rules[int(self.rng.integers(len(self.rules)))]
        while True:
            row = self.rng.integers(0, 2, size=self.width, dtype=np.uint8)
            self.draws += 1
            if covers_all(row):
                break
        self.accepted += 1
        self.length_counts[time] += 1
        result = example(rule, row, time)
        result.update(rule_id=rule, seed_id=self.accepted - 1)
        return result


def validation_examples(manifest, lengths, seeds_per_rule=8):
    return [example(rule, initial, time) for rule in manifest["validation_rules"] for time in lengths for initial in manifest["validation_seed_rows"][:seeds_per_rule]]


@torch.inference_mode()
def greedy_rollout(model, grids, total_rows):
    width = grids[0].shape[1]
    device = next(model.parameters()).device
    ids = torch.from_numpy(np.stack([prompt(grid) for grid in grids])).long().to(device)
    steps = (total_rows - 2) * width
    cache = _new_cache(model, len(grids), ids.shape[1] + steps, device)
    logits = model(ids, kv_cache=cache)[:, -1, :]
    decoded = torch.empty((len(grids), steps), dtype=torch.uint8, device=device)
    for index in range(steps):
        bits = logits[:, :2].argmax(dim=-1)
        decoded[:, index] = bits
        if index + 1 < steps:
            logits = model(bits[:, None], kv_cache=cache)[:, -1, :]
    return decoded.cpu().numpy().reshape(len(grids), total_rows - 2, width)


def rollout_profile(pred, grid, rule, teacher_pred=None):
    pred, grid = np.asarray(pred), np.asarray(grid)
    previous = np.concatenate([grid[1:2], pred[:-1]], axis=0)
    codes = neighborhood_codes(previous)
    expected = (rule >> codes) & 1
    wrong, violations = pred != grid[2:], pred != expected
    true_codes = neighborhood_codes(grid[:-1])
    masks = sum(np.any(true_codes == code, axis=1).astype(np.uint16) << code for code in range(8))
    coverage = np.array([int(np.bitwise_or.reduce(masks[max(0, t-33):t-1])).bit_count() for t in range(2, len(grid))])
    per_code = np.stack([np.sum(codes == code, axis=1) for code in range(8)], axis=-1)
    per_code_violations = np.stack([np.sum((codes == code) & violations, axis=1) for code in range(8)], axis=-1)
    return {"wrong": wrong, "violations": violations, "propagation": wrong & ~violations, "compensating": ~wrong & violations,
            "teacher_wrong": teacher_pred != grid[2:] if teacher_pred is not None else np.zeros_like(wrong),
            "coverage": coverage, "neighborhood_counts": per_code, "neighborhood_violations": per_code_violations}


def summarize(profile, start, end):
    """Absolute CA row interval [start,end), where X0/X1 are observed."""
    sl = slice(start - 2, end - 2)
    wrong, violations = profile["wrong"][sl], profile["violations"][sl]
    bad_rows, bad_rule_rows = np.any(wrong, axis=1), np.any(violations, axis=1)
    first = np.flatnonzero(bad_rows)
    first_rule = np.flatnonzero(bad_rule_rows)
    coverage = profile["coverage"][sl]
    return {"start_row": start, "end_row_exclusive": end, "predicted_cells": int(wrong.size),
        "bit_accuracy": float(1 - wrong.mean()), "teacher_forced_bit_accuracy": float(1 - profile["teacher_wrong"][sl].mean()),
        "row_exact_rate": float(1 - bad_rows.mean()), "grid_exact": int(not bad_rows.any()),
        "first_error_row": int(first[0] + start) if first.size else -1,
        "first_rule_violation_row": int(first_rule[0] + start) if first_rule.size else -1,
        "longest_exact_prefix": int(first[0]) if first.size else len(wrong),
        "raw_wrong_bits": int(wrong.sum()), "rule_violation_count": int(violations.sum()), "rule_violation_rate": float(violations.mean()),
        "propagation_only_count": int(profile["propagation"][sl].sum()), "compensating_violation_count": int(profile["compensating"][sl].sum()),
        "hamming_by_row": wrong.mean(axis=1).tolist(), "rule_violation_by_row": violations.sum(axis=1).tolist(),
        "recent_true_coverage_by_row": coverage.tolist(),
        "neighborhood_counts": profile["neighborhood_counts"][sl].sum(axis=0).tolist(),
        "neighborhood_violations": profile["neighborhood_violations"][sl].sum(axis=0).tolist(),
        "coverage_cell_counts": (np.bincount(coverage, minlength=9) * wrong.shape[1]).tolist(),
        "coverage_rule_violations": np.bincount(coverage, weights=violations.sum(axis=1), minlength=9).astype(int).tolist()}
