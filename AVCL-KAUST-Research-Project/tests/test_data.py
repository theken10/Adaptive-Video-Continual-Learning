from pathlib import Path

import pytest

from avcl.data import read_ucf101_split


def _write_split_files(root: Path):
    split_dir = root / "splits"
    video_root = root / "videos"
    split_dir.mkdir()
    (split_dir / "classInd.txt").write_text("1 ApplyEyeMakeup\n2 BabyCrawling\n", encoding="utf-8")
    (split_dir / "trainlist01.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi 1\n"
        "BabyCrawling/v_BabyCrawling_g01_c01.avi 2\n",
        encoding="utf-8",
    )
    (split_dir / "testlist01.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g02_c01.avi\n",
        encoding="utf-8",
    )
    return video_root, split_dir


def test_read_ucf101_split_maps_labels_to_zero_based_indices(tmp_path):
    video_root, split_dir = _write_split_files(tmp_path)

    train, classes = read_ucf101_split(video_root, split_dir, split=1, subset="train")
    test, _ = read_ucf101_split(video_root, split_dir, split=1, subset="test")

    assert classes == {"ApplyEyeMakeup": 0, "BabyCrawling": 1}
    assert [record.label for record in train] == [0, 1]
    assert [record.label for record in test] == [0]


def test_read_ucf101_split_rejects_label_mismatch(tmp_path):
    video_root, split_dir = _write_split_files(tmp_path)
    (split_dir / "trainlist01.txt").write_text(
        "ApplyEyeMakeup/video.avi 2\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Label mismatch"):
        read_ucf101_split(video_root, split_dir, split=1, subset="train")


@pytest.mark.parametrize("split", [0, 4])
def test_read_ucf101_split_rejects_invalid_split_number(tmp_path, split):
    _, split_dir = _write_split_files(tmp_path)

    with pytest.raises(ValueError, match="split must be"):
        read_ucf101_split(tmp_path / "videos", split_dir, split=split)
