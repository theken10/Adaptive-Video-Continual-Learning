import numpy as np
import pytest

from avcl.selection import (
    adaptive_indices,
    diversity_indices,
    motion_indices,
    random_indices,
    uniform_indices,
)


FRAMES = [np.full((4, 4, 3), i * 20, dtype=np.uint8) for i in range(5)]
SELECTORS = [
    pytest.param(lambda budget: uniform_indices(5, budget), id="uniform"),
    pytest.param(lambda budget: random_indices(5, budget), id="random"),
    pytest.param(lambda budget: motion_indices(FRAMES, budget), id="motion"),
    pytest.param(lambda budget: diversity_indices(FRAMES, budget), id="diversity"),
    pytest.param(lambda budget: adaptive_indices(FRAMES, budget), id="adaptive"),
]


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("budget", [2.5, "3", None, -1, True])
def test_selectors_reject_invalid_budgets(selector, budget):
    with pytest.raises(ValueError, match="budget must be a non-negative integer"):
        selector(budget)


@pytest.mark.parametrize("selector", SELECTORS)
def test_selectors_preserve_zero_budget_behavior(selector):
    assert selector(0) == []


@pytest.mark.parametrize("selector", SELECTORS)
def test_selectors_cap_output_to_available_frames(selector):
    assert selector(10) == list(range(5))


@pytest.mark.parametrize("selector", SELECTORS)
def test_selectors_return_exact_integer_budget_when_truncating(selector):
    selected = selector(3)
    assert len(selected) == 3
    assert len(set(selected)) == 3
    assert all(0 <= index < 5 for index in selected)
