from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from mhmt import splits
from mhmt.data import make_datasets
from mhmt.original_runtime import parse_original_args


def test_stratified_counts_and_local_random_state():
    labels = [0] * 59 + [1] * 113 + [2] * 114
    train, val = splits.split_train_val_indices(labels, 42)
    assert Counter(labels[i] for i in val) == {0: 12, 1: 23, 2: 23}
    assert sorted(train + val) == list(range(len(labels)))
    assert (train, val) == splits.split_train_val_indices(labels, 42)
    _, unstratified = splits.split_train_val_indices(labels, 42, stratified=False)
    assert len(unstratified) == 57


def test_annotation_subsets_are_nested_and_sampled_per_class():
    samples = [(i, i % 2) for i in range(22)]
    previous = set()
    for f in [0.25, 0.5, 0.75, 1.0]:
        subset = splits.annotation_subset(samples, 123, f)
        assert Counter(label for _, label in subset) == {0: int(11 * f), 1: int(11 * f)}
        assert previous < set(subset)
        previous = set(subset)
    assert subset == samples


def test_corn_groups_and_fixed_test():
    records = [(Path(f"{i}___leaf{i}.JPG"), 0, i) for i in range(30)]
    records.extend([(Path("x___leaf5 copy 2.JPG"), 0, 101), (Path("y___other.JPG"), 0, 101)])
    grouped = {records[i][0] for i in (5, 30, 31)}
    tests, vals = set(), set()
    for seed in (21, 42, 123, 1568, 3407):
        parts = splits.split_corn(records, seed)
        assert sum(len(part) for part in parts.values()) == len(records)
        assert sum(grouped.issubset({p for p, _ in part}) for part in parts.values()) == 1
        tests.add(tuple(parts["test"]))
        vals.add(tuple(parts["val"]))
    assert len(tests) == 1 and len(vals) > 1
    with pytest.raises(ValueError, match="不同"):
        splits.split_corn(records + [(Path("z.JPG"), 1, 101)], 42)


def test_raw_corn_verifies_files_and_preserves_class_order(tmp_path, monkeypatch):
    import hashlib

    color = tmp_path / "raw" / "color"
    digest = hashlib.sha256()
    for name in sorted(splits.CORN_DIRS):
        folder = color / name
        folder.mkdir(parents=True)
        for i in range(5):
            path = folder / f"{i}___image{i}.JPG"
            Image.new("RGB", (10, 10), (50 * splits.CORN_DIRS.index(name), 40 * i, 1)).save(path)
            raw = path.read_bytes()
            blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
            digest.update(f"{path.relative_to(tmp_path).as_posix()}\t{blob}\n".encode())
    with pytest.raises(ValueError, match="PlantVillage"):
        make_datasets(tmp_path, species="corn", seed=42)
    monkeypatch.setattr(splits, "CORN_DIGEST", digest.hexdigest())
    datasets, classes = make_datasets(tmp_path, species="corn", seed=42)
    assert classes == ["Common Rust", "Gray Spot", "Healthy", "Leaf Blight"]
    assert [len(datasets[k]) for k in ("train", "val", "test")] == [12, 4, 4]
    for dataset in datasets.values():
        assert all(path.parent.name == splits.CORN_DIRS[label] for path, label in dataset.samples)
    again, _ = make_datasets(color, species="corn", seed=3407)
    assert again["test"].samples == datasets["test"].samples


@pytest.mark.parametrize("method,stage,default", [
    ("SimCLR", "head_tail", True), ("SimCLR", "tail", False), ("code", "tail", True)
])
def test_original_script_split_mode(tmp_path, monkeypatch, method, stage, default):
    for name in ("train", "test"):
        (tmp_path / name).mkdir()
    checkpoint = tmp_path / "dummy.pth"
    checkpoint.touch()
    script = tmp_path / method / "entry.py"
    argv = [str(script), "--data-root", str(tmp_path), "--checkpoint", str(checkpoint)]
    monkeypatch.setattr("sys.argv", argv)
    args = parse_original_args(script, "datepalm", stage, 42, 1)
    assert args.stratified is default
    monkeypatch.setattr("sys.argv", argv + ["--no-stratified" if default else "--stratified"])
    args = parse_original_args(script, "datepalm", stage, 42, 1)
    assert args.stratified is not default
