from __future__ import annotations

import numpy as np


def _validated_matrix(matrix: np.ndarray, trained_task: int) -> np.ndarray:
    """Validate the task-accuracy matrix before computing continual-learning metrics."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be a square 2D task-accuracy matrix")
    if isinstance(trained_task, bool) or not isinstance(trained_task, (int, np.integer)):
        raise TypeError("trained_task must be an integer task index")
    if not 0 <= trained_task < values.shape[0]:
        raise ValueError("trained_task is outside the matrix task range")
    return values


def average_accuracy(matrix: np.ndarray, trained_task: int) -> float:
    matrix = _validated_matrix(matrix, trained_task)
    values = matrix[trained_task, :trained_task + 1]
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else float("nan")


def forgetting(matrix: np.ndarray, trained_task: int) -> float:
    matrix = _validated_matrix(matrix, trained_task)
    values = []
    for task in range(trained_task):
        history = matrix[task:trained_task + 1, task]
        history = history[~np.isnan(history)]
        current = matrix[trained_task, task]
        if len(history) and not np.isnan(current):
            values.append(float(history.max() - current))
    return float(np.mean(values)) if values else 0.0


def backward_transfer(matrix: np.ndarray, trained_task: int) -> float:
    matrix = _validated_matrix(matrix, trained_task)
    values = []
    for task in range(trained_task):
        initial, current = matrix[task, task], matrix[trained_task, task]
        if not np.isnan(initial) and not np.isnan(current):
            values.append(float(current - initial))
    return float(np.mean(values)) if values else 0.0
