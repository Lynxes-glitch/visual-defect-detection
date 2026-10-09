"""Image loading + the MVTec AD folder layout.

MVTec AD organizes every category like this::

    <category>/train/good/*.png          defect-free images used to fit
    <category>/test/<defect_type>/*.png  test images, one folder per defect
    <category>/test/good/*.png           defect-free test images

`mvtec_train_paths` and `mvtec_test_set` understand that layout. Plain
folders of your own photos work too: `list_images` + `load_image` is all
the "dataset" you need.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images_in(folder):
    """All image files directly inside `folder`, sorted (may be empty)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]


def list_images(folder):
    """Sorted image paths directly inside `folder`; raises if there are none.

    Common mistake: pointing this at the category root instead of the
    folder that actually contains the PNGs (e.g. train/good).
    """
    paths = _images_in(folder)
    if not paths:
        raise FileNotFoundError(
            f"no images in {folder!s} — point at the folder CONTAINING the "
            "PNGs (e.g. data/mvtec/bottle/train/good), not the category root"
        )
    return paths


def load_image(path, size=(256, 256)):
    """One image -> HWC float32 array in [0, 1], RGB, resized to `size`.

    Keep `size` identical between fit and scoring: the feature grid is
    derived from the input size, and mixing sizes breaks the comparison.
    """
    img = Image.open(path).convert("RGB")
    if size is not None:
        size = (size, size) if isinstance(size, int) else tuple(size)
        if img.size != size:
            img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def mvtec_train_paths(category_root):
    """Paths of the defect-free training images: <root>/train/good/*."""
    return list_images(Path(category_root) / "train" / "good")


def mvtec_test_set(category_root):
    """The whole test split of an MVTec category.

    Returns (paths, labels, defect_types) where label 1 = defective,
    0 = good. The `good` folder under test/ supplies the negatives.
    """
    test_root = Path(category_root) / "test"
    paths, labels, types = [], [], []
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        for p in _images_in(defect_dir):
            paths.append(p)
            is_good = defect_dir.name == "good"
            labels.append(0 if is_good else 1)
            types.append(defect_dir.name)
    if not paths:
        raise FileNotFoundError(
            f"no test images under {test_root!s} — expected "
            "<category>/test/<defect_type>/*.png sub-folders"
        )
    return paths, np.asarray(labels), types
