import numpy as np
import pytest

from avcl.metrics import average_accuracy, backward_transfer, forgetting


def test_continual_metrics():
    matrix = np.array([[.8, np.nan, np.nan], [.6, .9, np.nan], [.5, .85, .7]])
    assert abs(average_accuracy(matrix, 2) - (.5 + .85 + .7) / 3) < 1e-8
    assert forgetting(matrix, 2) > 0
    assert backward_transfer(matrix, 2) < 0


@pytest.mark.parametrize("metric", [average_accuracy, forgetting, backward_transfer])
def test_metrics_reject_non_square_matrices(metric):
    with pytest.raises(ValueError, match="square 2D"):
        metric(np.zeros((2, 3)), 1)


@pytest.mark.parametrize("task", [True, 1.5, "1"])
def test_metrics_require_integer_task_index(task):
    with pytest.raises(TypeError, match="integer"):
        average_accuracy(np.eye(2), task)


@pytest.mark.parametrize("task", [-1, 2])
def test_metrics_reject_out_of_range_task_index(task):
    with pytest.raises(ValueError, match="outside"):
        forgetting(np.eye(2), task)


def test_metrics_handle_missing_history_values():
    matrix = np.array([[.8, np.nan], [np.nan, .7]])
    assert np.isnan(average_accuracy(matrix, 0)) is False
    assert forgetting(matrix, 1) == 0.0
    assert backward_transfer(matrix, 1) == 0.0
