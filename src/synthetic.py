"""Synthetic texture images so the whole pipeline runs before MVTec AD exists.

Normal: a vertical-stripe texture (like a knitted/ribbed surface) fixed
across all images — a production line always photographs the same object
under the same light — with only sensor noise and slight exposure wobble
varying. Defects: bright/dark blob, dark scratch, missing-stripe band,
placed and sized randomly.

Deterministic given a seed. IMPORTANT: an AUROC measured on these proves
the code runs end to end; it says nothing about real defects. Only an
MVTec category run produces an honest number.
"""
from __future__ import annotations

import numpy as np

IMG_SIZE = 256
STRIPE_PERIOD = 32  # = 256/8, so every feature cell sees exactly one period

# Fixed per-channel base brightness and stripe amplitude.
_BASES = (0.50, 0.48, 0.52)
_AMPS = (0.12, 0.10, 0.08)


def normal_image(rng):
    """One defect-free image: stripes + sensor noise + exposure wobble."""
    x = np.arange(IMG_SIZE, dtype=np.float32)
    wave = np.sin(2.0 * np.pi * x / STRIPE_PERIOD)
    img = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for c in range(3):
        img[..., c] = _BASES[c] + _AMPS[c] * wave[None, :]
    img += rng.normal(0.0, 0.015, img.shape).astype(np.float32)  # sensor noise
    img += np.float32(rng.uniform(-0.02, 0.02))                  # exposure wobble
    return np.clip(img, 0.0, 1.0)


def add_blob(img, rng, center=None):
    """Round bright/dark spot (dirt, dent, bubble)."""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    if center is None:
        cy, cx = rng.uniform(40, IMG_SIZE - 40, size=2)
    else:
        cy, cx = center
    r = rng.uniform(12, 22)
    amp = rng.choice([-0.40, 0.45])
    bump = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * r * r))
    img = img + np.float32(amp) * bump[..., None].astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def add_scratch(img, rng):
    """Thin dark line at a random angle (the classic 'scratch' defect)."""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    x0, y0 = rng.uniform(30, IMG_SIZE - 30, size=2)
    ang = rng.uniform(0.0, np.pi)
    ln = rng.uniform(70, 130)
    dx, dy = ln * np.cos(ang), ln * np.sin(ang)
    # Distance from every pixel to the segment: standard vector projection,
    # clamped so points beyond the endpoints count the endpoint distance.
    px, py = xx - x0, yy - y0
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    d = np.sqrt((px - t * dx) ** 2 + (py - t * dy) ** 2)
    img = img - np.float32(0.45) * np.exp(-(d ** 2) / (2 * 1.8 ** 2))[..., None].astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def add_missing_stripe(img, rng):
    """A vertical band where the texture is gone (material missing/worn)."""
    img = img.copy()
    w = int(rng.integers(18, 32))
    x0 = int(rng.integers(4, IMG_SIZE - w - 4))
    img[:, x0 : x0 + w, :] = np.float32(0.38) + rng.normal(
        0.0, 0.01, (IMG_SIZE, w, 3)
    ).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


DEFECTS = {"blob": add_blob, "scratch": add_scratch, "missing_stripe": add_missing_stripe}


def defective_image(rng, kind=None):
    """One defective image: normal texture + one random defect."""
    img = normal_image(rng)
    kind = kind if kind is not None else str(rng.choice(sorted(DEFECTS)))
    return DEFECTS[kind](img, rng)


def make_dataset(n_train=24, n_test_normal=12, n_test_defective=12, seed=0):
    """(train_images, test_images, test_labels) — labels 0 = good, 1 = defect."""
    rng = np.random.default_rng(seed)
    train = [normal_image(rng) for _ in range(n_train)]
    test, labels = [], []
    test += [normal_image(rng) for _ in range(n_test_normal)]
    labels += [0] * n_test_normal
    test += [defective_image(rng) for _ in range(n_test_defective)]
    labels += [1] * n_test_defective
    return train, test, np.asarray(labels)
