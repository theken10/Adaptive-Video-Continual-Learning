import numpy as np
import pytest

from avcl.selection import uniform_indices, random_indices, adaptive_indices


def test_uniform_indices():
    assert uniform_indices(10, 4) == [0, 3, 6, 9]
    assert uniform_indices(0, 3) == []


def test_random_indices_are_deterministic():
    assert random_indices(10, 4, np.random.default_rng(7)) == random_indices(
        10, 4, np.random.default_rng(7)
    )


def test_adaptive_budget_and_order():
    frames = [np.full((8, 8, 3), i * 10, dtype=np.uint8) for i in range(10)]
    idx = adaptive_indices(frames, 4)
    assert len(idx) == 4 and idx == sorted(set(idx))


@pytest.mark.parametrize(
    "frames,budget",
    [
        ([], 0),
        ([], 3),
        ([np.zeros((4, 4, 3), dtype=np.uint8)], 1),
        ([np.zeros((4, 4, 3), dtype=np.uint8)], 5),
    ],
)
@pytest.mark.parametrize(
    "weights",
    [
        (float("nan"), 0.4, 0.2),
        (float("inf"), 0.0, 0.0),
        (-0.1, 0.6, 0.5),
        (0.0, 0.0, 0.0),
    ],
)
def test_adaptive_rejects_invalid_weights_before_early_returns(frames, budget, weights):
    with pytest.raises(
        ValueError, match="Weights must be finite, non-negative, and sum to > 0"
    ):
        adaptive_indices(
            frames,
            budget,
            motion_weight=weights[0],
            diversity_weight=weights[1],
            coverage_weight=weights[2],
        )


@pytest.mark.parametrize(
    "frames,budget",
    [
        ([], 0),
        ([], 3),
        ([np.zeros((4, 4, 3), dtype=np.uint8)], 1),
        ([np.zeros((4, 4, 3), dtype=np.uint8)], 5),
    ],
)
def test_adaptive_preserves_early_returns_for_valid_weights(frames, budget):
    assert adaptive_indices(frames, budget) == (
        [] if not frames or budget <= 0 else list(range(len(frames)))
    )


@pytest.mark.parametrize(
    "weights",
    [
        (1e308, 1e308, 1e308),
        (1e-320, 1e-320, 1e-320),
    ],
)
def test_adaptive_normalizes_extreme_finite_weights_like_equivalent_weights(weights):
    frames = [
        np.full((4, 4, 3), value, dtype=np.uint8)
        for value in (0, 10, 30, 80, 120, 180, 240)
    ]

    expected = adaptive_indices(frames, 3)
    actual = adaptive_indices(
        frames,
        3,
        motion_weight=weights[0],
        diversity_weight=weights[1],
        coverage_weight=weights[2],
    )

    assert actual == expected
