"""Check cumulative denominators and zero-based positions without model inference."""
import numpy as np

from ca.prediction_store import pack_binary_grid
from scripts.ca_fullrow_summary import aggregate, measure


def test_prefix_counts_include_correct_trajectories_and_exclude_prompt():
    grid = np.zeros((1024, 64), dtype=np.uint8)
    record = dict(rule_id=0, seed_id=0, ground_truth_grid=pack_binary_grid(grid),
                  predicted_rows=pack_binary_grid(grid[2:]),
                  teacher_predicted_rows=pack_binary_grid(grid[2:]))
    clean, a = measure(record, "A")
    assert clean["first_row"] is None and clean["first_column"] is None
    pred = grid[2:].copy()
    pred[254, [0, 63]] = 1
    pred[255, 3] = 1
    bad, b = measure(dict(record, predicted_rows=pack_binary_grid(pred)), "A")
    assert (bad["first_row"], bad["first_column"]) == (256, 0)
    series = aggregate("A", np.stack([a, b]))
    before, first, after = series[253:256]
    assert before["total_rows"] == 256 and before["exact"] == 2
    assert first["wrong_per_sample"] == 1 and first["ever_failed"] == 1
    assert first["cell_error_rate"] == 2 / (2 * 255 * 64)
    assert after["wrong_cells"] == after["violations"] == 3
    assert after["ever_failed_rate"] == 0.5 and after["teacher_accuracy"] == 1
    assert series[-1]["wrong_cells"] == 3 and series[-1]["exact"] == 1
