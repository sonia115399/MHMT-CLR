import hashlib

from PIL import Image

from mhmt import splits


def corn_fixture(tmp_path):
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
    return color, digest.hexdigest()
