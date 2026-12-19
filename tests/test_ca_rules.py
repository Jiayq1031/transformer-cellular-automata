import numpy as np
import pytest

from ca.automaton import evolve, rule_output, step


def test_rule_lookup_exhaustive_matches_rule_bits():
    for rule in range(256):
        for left in (0, 1):
            for center in (0, 1):
                for right in (0, 1):
                    code = 4 * left + 2 * center + right
                    assert rule_output(rule, left, center, right) == ((rule >> code) & 1)


def test_rule30_truth_table():
    outputs = [rule_output(30, *bits) for bits in ((1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0))]
    assert outputs == [0, 0, 0, 1, 1, 1, 1, 0]


def test_fixed_zero_boundaries_are_used():
    assert np.array_equal(step(30, np.array([1], dtype=np.uint8)), np.array([1], dtype=np.uint8))
    assert np.array_equal(step(30, np.array([1, 0, 0], dtype=np.uint8)), np.array([1, 1, 0], dtype=np.uint8))
    assert np.array_equal(step(30, np.array([0, 0, 1], dtype=np.uint8)), np.array([0, 1, 1], dtype=np.uint8))


def test_periodic_boundary_wraps_the_global_row():
    row = np.array([1, 0, 0], dtype=np.uint8)
    assert np.array_equal(step(90, row, boundary="periodic"), np.array([0, 1, 1], dtype=np.uint8))
    assert np.array_equal(step(30, row), np.array([1, 1, 0], dtype=np.uint8))


def test_invalid_boundary_is_rejected():
    with pytest.raises(ValueError):
        step(30, np.array([0, 1], dtype=np.uint8), boundary="open")


def test_evolve_is_synchronous_and_keeps_initial_row():
    initial = np.array([0, 0, 1, 0, 0], dtype=np.uint8)
    trajectory = evolve(30, initial, 4)
    assert trajectory.shape == (4, 5)
    assert np.array_equal(trajectory[0], initial)
    assert np.array_equal(trajectory[1], np.array([0, 1, 1, 1, 0], dtype=np.uint8))


@pytest.mark.parametrize("bad_rule", [-1, 256, 1.5, True])
def test_invalid_rules_are_rejected(bad_rule):
    with pytest.raises((TypeError, ValueError)):
        rule_output(bad_rule, 0, 0, 0)
