import torch

from avcl.memory import ReplayBuffer, ReplayItem


def _item(label, source, frames=5):
    # Distinct frame values make selection deterministic and observable.
    tensor = torch.stack([
        torch.full((3, 8, 8), float(i) / 10.0)
        for i in range(frames)
    ])
    return ReplayItem(tensor, label, source)


def test_replay_buffer_enforces_frame_budget():
    buffer = ReplayBuffer(frame_budget=3)
    buffer.update([_item(0, "a"), _item(1, "b")])
    assert buffer.stored_frames <= 3


def test_zero_budget_clears_memory():
    buffer = ReplayBuffer(frame_budget=0)
    buffer.update([_item(0, "a")])
    assert buffer.items == []
    assert buffer.stored_frames == 0


def test_class_balanced_round_robin_keeps_multiple_classes():
    buffer = ReplayBuffer(frame_budget=4)
    buffer.update([_item(0, "a", 3), _item(0, "b", 3), _item(1, "c", 3)])
    labels = {item.label for item in buffer.items}
    assert labels == {0, 1}
    assert buffer.stored_frames <= 4
