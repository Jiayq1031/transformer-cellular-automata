"""Reference and vectorized generators for elementary cellular automata."""

from __future__ import annotations

from typing import Iterable

import numpy as np


BOUNDARIES = ("fixed_zero", "periodic")


def _validate_rule(rule: int) -> int:
    if isinstance(rule, bool) or not isinstance(rule, (int, np.integer)):
        raise TypeError("rule must be an integer")
    rule = int(rule)
    if not 0 <= rule <= 255:
        raise ValueError("rule must be in [0, 255]")
    return rule


def rule_output(rule: int, left: int, center: int, right: int) -> int:
    """Return one Rule-0..255 output for a three-bit neighborhood."""
    rule = _validate_rule(rule)
    values = (left, center, right)
    if any(int(v) not in (0, 1) for v in values):
        raise ValueError("neighborhood values must be 0 or 1")
    code = 4 * int(left) + 2 * int(center) + int(right)
    return (rule >> code) & 1


def step(
    rule: int,
    row: Iterable[int] | np.ndarray,
    *,
    boundary: str = "fixed_zero",
) -> np.ndarray:
    """Synchronously update a binary row with an explicit boundary mode."""
    rule = _validate_rule(rule)
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
    current = np.asarray(row, dtype=np.uint8)
    if current.ndim != 1:
        raise ValueError("row must be one-dimensional")
    if np.any(current > 1):
        raise ValueError("row must contain only 0 and 1")
    if boundary == "periodic":
        left = np.roll(current, 1)
        right = np.roll(current, -1)
    else:
        left = np.empty_like(current)
        right = np.empty_like(current)
        left[0] = 0
        left[1:] = current[:-1]
        right[-1] = 0
        right[:-1] = current[1:]
    codes = 4 * left + 2 * current + right
    table = ((rule >> np.arange(8, dtype=np.uint8)) & 1).astype(np.uint8)
    return table[codes]


def evolve(
    rule: int,
    initial_row: Iterable[int] | np.ndarray | str,
    time: int,
    *,
    boundary: str = "fixed_zero",
) -> np.ndarray:
    """Return a ``[time, width]`` uint8 trajectory including the initial row."""
    rule = _validate_rule(rule)
    if isinstance(time, bool) or not isinstance(time, (int, np.integer)):
        raise TypeError("time must be an integer")
    time = int(time)
    if time < 1:
        raise ValueError("time must be >= 1")
    if isinstance(initial_row, str):
        if not initial_row or set(initial_row) - {"0", "1"}:
            raise ValueError("initial_row string must contain only 0 and 1")
        initial = np.fromiter((int(bit) for bit in initial_row), dtype=np.uint8, count=len(initial_row))
    else:
        initial = np.asarray(initial_row, dtype=np.uint8)
    if initial.ndim != 1:
        raise ValueError("initial_row must be one-dimensional")
    if np.any(initial > 1):
        raise ValueError("initial_row must contain only 0 and 1")
    trajectory = np.empty((time, initial.size), dtype=np.uint8)
    trajectory[0] = initial
    for row_index in range(1, time):
        trajectory[row_index] = step(rule, trajectory[row_index - 1], boundary=boundary)
    return trajectory
