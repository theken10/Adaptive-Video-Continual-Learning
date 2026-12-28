import numpy as np
import pytest

from avcl.selection import adaptive_indices, diversity_indices, motion_indices, uniform_indices


def _frames(count=8):
    return [
        np.full((8, 8, 3), value, dtype=np.uint8)
        for value in np.linspace(0, 255, count, dtype=np.uint8)
    ]


@pytest.mark.parametrize("selector", [uniform_indices, motion_indices, diversity_indices, adaptive_indices])
def test_selectors_respect_budget_and_return_sorted_unique_indices(selector):
    indices = selector(8, 3) if selector is uniform_indices else selector(_frames(), 3)
    assert len(indices) == 3
    assert indices == sorted(set(indices))
    assert all(0 <= index < 8 for index in indices)


@pytest.mark.parametrize(
    "weights",
    [
        (-0.1, 0.5, 0.6),
        (float("nan"), 0.5, 0.5),
        (0.0, 0.0, 0.0),
    ],
)
def test_adaptive_selector_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="Weights"):
        adaptive_indices(_frames(), 3, *weights)


def test_selectors_return_all_frames_when_budget_is_large():
    frames = _frames(4)
    assert motion_indices(frames, 8) == [0, 1, 2, 3]
    assert diversity_indices(frames, 8) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "weights",
    [
        (True, 0.5, 0.5),
        (False, 0.5, 0.5),
        (np.bool_(True), 0.5, 0.5),
        ("0.4", 0.4, 0.2),
    ],
)
def test_adaptive_selector_rejects_boolean_and_non_numeric_weights(weights):
    with pytest.raises(ValueError, match="real numeric"):
        adaptive_indices(_frames(), 3, *weights)


@pytest.mark.parametrize("selector", [uniform_indices, motion_indices, diversity_indices, adaptive_indices])
def test_selectors_are_reproducible_for_identical_inputs(selector):
    frames = _frames(8)
    first = selector(8, 3) if selector is uniform_indices else selector(frames, 3)
    second = selector(8, 3) if selector is uniform_indices else selector(frames, 3)
    assert first == second
