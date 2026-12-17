"""下游数据划分。保留各次运行的样本顺序，使用独立的随机数生成器。"""
import hashlib
import os
import random
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CORN_DIRS = (
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___healthy",
    "Corn_(maize)___Northern_Leaf_Blight",
)
CORN_PROTOCOL = "plantvillage_7f7ecc7_grouped_fixed_test"
CORN_CLASSES = ("Common Rust", "Gray Spot", "Healthy", "Leaf Blight")
# PlantVillage 7f7ecc7，按相对路径排序后对每行「路径、制表符、Git blob ID、换行」求摘要。
CORN_DIGEST = "5ef41a48ae909ad65d7605fd7be4f102631e7e1d4c27c941cba47c1ecbabb360"


def split_train_val_indices(labels, seed, val_split=0.2, stratified=True):
    """按类抽取验证样本，保留原脚本可选的整池打乱模式。"""
    if not 0 < val_split < 1:
        raise ValueError("验证比例必须介于 0 和 1 之间。")
    grouped = defaultdict(list)
    for i, label in enumerate(labels):
        grouped[label if stratified else 0].append(i)
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(grouped):
        indices = grouped[label]
        rng.shuffle(indices)
        n = min(len(indices) - 1, max(1, round(len(indices) * val_split)))
        val.extend(indices[:n])
        train.extend(indices[n:])
    if stratified:
        rng.shuffle(train)
        rng.shuffle(val)
    return train, val


def annotation_subset(train, seed, fraction):
    """固定训练划分中逐类洗牌，各标注比例取相同排列的前缀。"""
    if not 0 < fraction <= 1:
        raise ValueError("标注比例必须大于 0 且不超过 1。")
    if fraction == 1.0:
        return train
    rng = random.Random(20261008 + seed)
    groups = defaultdict(list)
    for sample in train:
        groups[sample[1]].append(sample)
    selected = []
    for label in sorted(groups):
        items = groups[label]
        rng.shuffle(items)
        selected.extend(items[:int(len(items) * fraction)])
    return selected


def corn_color_dir(root):
    root = Path(root)
    if (root / "raw" / "color").is_dir():
        return root / "raw" / "color"
    if any((root / name).is_dir() for name in CORN_DIRS):
        return root
    return None


def _corn_records(color):
    digest = hashlib.sha256()
    records = []
    for name in sorted(CORN_DIRS):
        label = CORN_DIRS.index(name)
        for path in sorted((color / name).iterdir()):
            if path.suffix.lower() != ".jpg" or path.name.startswith(".") or not path.is_file():
                continue
            raw = path.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            digest.update(f"raw/color/{name}/{path.name}\t{blob}\n".encode())
            with Image.open(BytesIO(raw)) as image:
                rgb = image.convert("RGB")
                pixel = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).digest()
            records.append((path, label, pixel))
    if digest.hexdigest() != CORN_DIGEST:
        raise ValueError("玉米文件与 PlantVillage 7f7ecc7 的 3,852 张原图不一致，请核对文件名和内容。")
    return records


def _pick_groups(groups, seed):
    """按整组选择样本，使图片总数尽量接近该类别的 20%。"""
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    target = round(sum(groups.values()) * 0.2)
    chosen, count = set(), 0
    for key in ordered:
        size = groups[key]
        if abs(count + size - target) < abs(count - target):
            chosen.add(key)
            count += size
    return chosen


def split_corn(records, seed):
    """同源标识或解码 RGB 相同的图像留在同一分区，所有种子共用测试集。"""
    parents = {}

    def parent(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    pixels = {}
    samples = []
    for path, label, pixel in records:
        base = path.stem.split("___")[-1].casefold().strip()
        key = str(label) + "/" + re.sub(r"\s*copy(?:\s*\d+)?\s*$", "", base).strip()
        if pixel in pixels:
            previous, other_label = pixels[pixel]
            if label != other_label:
                raise ValueError("同一像素内容对应不同的玉米类别。")
            parents[parent(key)] = parent(previous)
        pixels[pixel] = key, label
        samples.append((path, label, key))

    groups = [defaultdict(int) for _ in CORN_CLASSES]
    for _, label, key in samples:
        groups[label][parent(key)] += 1
    test, val = set(), set()
    for label, sizes in enumerate(groups):
        test.update(_pick_groups(sizes, 20261208 + label))
        remaining = {k: n for k, n in sizes.items() if k not in test}
        val.update(_pick_groups(remaining, seed + label))

    parts = {"train": [], "val": [], "test": []}
    for path, label, key in samples:
        group = parent(key)
        split = "test" if group in test else "val" if group in val else "train"
        parts[split].append((path, label))
    return parts


def _class_dirs(root):
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _folder_samples(root, classes):
    # 原始加载器只对类别排序，类内保留文件系统枚举顺序。
    samples = []
    for label, name in enumerate(classes):
        folder = root / name
        for item in os.listdir(folder):
            path = folder / item
            if not item.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                samples.append((path, label))
    return samples


def partition_files(root, species, seed, fraction=1.0, stratified=True):
    root = Path(root)
    color = corn_color_dir(root) if species == "corn" else None
    if color is not None:
        parts = split_corn(_corn_records(color), seed)
        classes = list(CORN_CLASSES)
        protocol = CORN_PROTOCOL
    else:
        classes = _class_dirs(root / "train")
        if classes != _class_dirs(root / "test"):
            raise ValueError("train 与 test 的类别目录必须一致。")
        source = _folder_samples(root / "train", classes)
        train, val = split_train_val_indices([y for _, y in source], seed, stratified=stratified)
        parts = {"train": [source[i] for i in train], "val": [source[i] for i in val],
                 "test": _folder_samples(root / "test", classes)}
        protocol = "fixed_test_stratified_80_20" if stratified else "fixed_test_shuffled_80_20"
    parts["train"] = annotation_subset(parts["train"], seed, fraction)
    if not all(parts.values()):
        raise ValueError("训练、验证和测试集均需要图像。")
    return parts, classes, protocol
