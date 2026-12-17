import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from mhmt.splits import IMAGE_EXTENSIONS, partition_files
from mhmt.transforms import downstream_transform


def image_files(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file()
                  and p.suffix.lower() in IMAGE_EXTENSIONS
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))


def content_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SplitDataset(Dataset):
    def __init__(self, samples, classes, transform, protocol):
        self.samples = samples
        self.classes = classes
        self.transform = transform
        self.protocol = protocol

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def make_datasets(root, fraction=1.0, *, seed=None, species=None, stratified=True,
                  train_transform=None, eval_transform=None):
    if seed is None:
        seed = torch.initial_seed()
    parts, classes, protocol = partition_files(root, species, seed, fraction, stratified)
    if train_transform is None:
        train_transform = downstream_transform(True)
    if eval_transform is None:
        eval_transform = downstream_transform(False)
    return {
        name: SplitDataset(rows, classes, train_transform if name == "train" else eval_transform, protocol)
        for name, rows in parts.items()
    }, classes
