import pytest

from gesture_controller.evaluation.datasets import DATASETS, check_archive_paths, load_samples, split_of


def test_split_is_deterministic_and_roughly_half():
    names = [f"rock/{i}.jpg" for i in range(400)]
    splits = [split_of(n) for n in names]
    assert splits == [split_of(n) for n in names]
    assert set(splits) == {"dev", "test"}
    assert 150 < splits.count("dev") < 250


def _make_dataset(root, per_class=6):
    for folder in ("rock", "paper", "none"):
        (root / folder).mkdir(parents=True)
        for i in range(per_class):
            (root / folder / f"{i}.jpg").write_bytes(b"x")
        (root / folder / "notes.txt").write_text("not an image")


def test_load_samples_maps_labels_and_splits(tmp_path):
    _make_dataset(tmp_path)
    classes = {"rock": "fist", "paper": "open_palm", "none": "other"}
    every = load_samples(tmp_path, classes, "all")
    assert len(every) == 18
    assert {s.label for s in every} == {"fist", "open_palm", "other"}
    dev, test = load_samples(tmp_path, classes, "dev"), load_samples(tmp_path, classes, "test")
    assert len(dev) + len(test) == 18
    assert not {s.path for s in dev} & {s.path for s in test}


def test_load_samples_errors(tmp_path):
    with pytest.raises(ValueError):
        load_samples(tmp_path, {"rock": "fist"}, "train")
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path, {"rock": "fist"})


def test_archive_paths_must_stay_inside_target(tmp_path):
    check_archive_paths(["data/a.jpg", "data/sub/b.jpg"], tmp_path / "ds")
    for bad in ("../evil.py", "data/../../evil.py", "/etc/passwd"):
        with pytest.raises(RuntimeError):
            check_archive_paths([bad], tmp_path / "ds")
    with pytest.raises(RuntimeError):  # a sibling folder that shares the prefix
        check_archive_paths(["../ds2/x"], tmp_path / "ds")


def test_registered_dataset_is_pinned():
    spec = DATASETS["rps_sample"]
    assert spec.url.startswith("https://")
    assert len(spec.sha256) == 64
    assert set(spec.classes.values()) == {"fist", "open_palm", "victory", "other"}
