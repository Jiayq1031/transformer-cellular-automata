"""Tests for lossless per-cell evaluation storage."""

import numpy as np
import pytest

from ca.prediction_store import pack_binary_grid, unpack_binary_grid


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (1023, 32), (1024, 64)])
def test_binary_grid_roundtrip(shape: tuple[int, int]) -> None:
    grid = np.random.default_rng(71).integers(0, 2, size=shape, dtype=np.uint8)
    assert np.array_equal(unpack_binary_grid(pack_binary_grid(grid)), grid)


def test_binary_grid_rejects_nonbinary() -> None:
    with pytest.raises(ValueError, match="binary"):
        pack_binary_grid(np.array([[0, 2]], dtype=np.uint8))


def test_binary_grid_rejects_truncated_payload() -> None:
    record = pack_binary_grid(np.ones((2, 8), dtype=np.uint8))
    record["data"] = "AA=="
    with pytest.raises(ValueError, match="length"):
        unpack_binary_grid(record)
