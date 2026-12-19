"""Compact, lossless storage for per-cell CA evaluation predictions."""

from __future__ import annotations

import base64

import numpy as np


def pack_binary_grid(grid: np.ndarray) -> dict[str, object]:
    """Encode a binary [rows, width] grid with explicit shape and bit order."""
    array = np.asarray(grid)
    if array.ndim != 2 or np.any((array != 0) & (array != 1)):
        raise ValueError("expected a binary [rows, width] grid")
    payload = np.packbits(array.astype(np.uint8).reshape(-1), bitorder="big")
    return {
        "shape": list(array.shape),
        "encoding": "base64-packbits-big",
        "data": base64.b64encode(payload.tobytes()).decode("ascii"),
    }


def unpack_binary_grid(record: dict[str, object]) -> np.ndarray:
    """Decode a grid produced by :func:`pack_binary_grid`."""
    if record.get("encoding") != "base64-packbits-big":
        raise ValueError("unsupported grid encoding")
    shape = tuple(int(x) for x in record["shape"])
    if len(shape) != 2 or any(x < 0 for x in shape):
        raise ValueError("invalid grid shape")
    raw = base64.b64decode(str(record["data"]), validate=True)
    required_bytes = (shape[0] * shape[1] + 7) // 8
    if len(raw) != required_bytes:
        raise ValueError("packed payload length does not match shape")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return bits[: shape[0] * shape[1]].reshape(shape).copy()
