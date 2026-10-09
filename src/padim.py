"""PaDiM core: per-patch Gaussians + Mahalanobis scoring. Pure numpy.

The idea in one breath
----------------------
For every patch position (i, j) of the feature grid, model the
distribution of feature vectors seen at that position across defect-free
images as a multivariate Gaussian: a mean mu_ij ("what a normal patch
here looks like") and a covariance Sigma_ij ("how much it wobbles, and
which features wobble together"). A new image is scored by the
Mahalanobis distance of each patch from its position's Gaussian — "how
many standard deviations from normal", correlations included. The result
is an 8x8 score map; smoothing it and taking the maximum gives one image
score (is it defective?), the map itself is the heatmap (where?).

No gradients, no training loop: fitting is one pass of statistics.

Reference: Defard et al., "PaDiM: a Patch Distribution Modeling Framework
for Anomaly Detection and Localization", ICPR 2021 (arXiv:2011.08785).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------- #
# Metrics & small helpers (numpy only — no scipy, no sklearn needed)
# ---------------------------------------------------------------------- #


def _blur1d(a, kernel, axis):
    """1-D correlation with `kernel` along `axis`, edge-padded."""
    n = a.shape[axis]
    r = len(kernel) // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    padded = np.pad(a, pad, mode="edge")
    out = np.zeros_like(a)
    for j, w in enumerate(kernel):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(j, j + n)
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur2d(arr, sigma):
    """Separable Gaussian blur (numpy only; scipy-free stand-in).

    Two 1-D passes (rows, then columns) == the 2-D Gaussian because the
    kernel is separable. sigma=0 disables smoothing.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if sigma <= 0:
        return arr
    radius = max(1, int(round(3.0 * sigma)))  # ±3σ captures ~99.7% of the mass
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    out = _blur1d(arr, k, axis=0)
    out = _blur1d(out, k, axis=1)
    return out


def _average_ranks(values):
    """Ranks 1..n with ties sharing the average rank (mini rankdata)."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks_sorted = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks_sorted[i : j + 1] = (i + j) / 2.0 + 1.0  # average of ranks i+1..j+1
        i = j + 1
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def auroc(scores, labels):
    """Area under the ROC curve, computed from ranks (Mann-Whitney U).

    labels: 1 = defective (positive), 0 = normal (negative).
    Interpretation: probability that a random defective image scores
    higher than a random normal one. 0.5 = no better than chance.

    We compute it directly instead of importing sklearn so the metric is
    ~20 lines you can read and the dependency list stays short.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel() != 0
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auroc needs at least one positive and one negative sample")
    ranks = _average_ranks(s)
    # AUC = (sum of positive ranks - n_pos(n_pos+1)/2) / (n_pos * n_neg)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _jet(x):
    """Classic 'jet' colormap approximation, x in [0,1] -> RGB in [0,1]."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def heatmap_overlay(image, score_map, alpha=0.45):
    """Blend a jet-coloured score map over the image.

    score_map (e.g. 8x8) is min-max normalized, bilinearly upsampled to the
    image size, coloured, and mixed over the photo. Returns HWC float [0,1].
    """
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]
    m = np.asarray(score_map, dtype=np.float32)
    m = (m - m.min()) / (m.max() - m.min() + 1e-12)
    m_img = np.asarray(
        Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    out = (1.0 - alpha) * img + alpha * _jet(m_img)
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------- #
# PaDiM itself
# ---------------------------------------------------------------------- #


class PaDiM:
    """One Gaussian per patch position, Mahalanobis scoring, npz persistence.

    Parameters
    ----------
    extractor : object with .extract(list_of_hwc_images), or None when the
        instance only holds loaded statistics (see `load`).
    n_dims : int or None. If set, keep a random subset of the feature
        dimensions (the paper's random dimensionality reduction, e.g. 448
        -> 128) to save memory and reduce noise. The subset is chosen once
        with `random_seed` and stored inside the model file.
    jitter : added to every covariance diagonal before inversion. With
        fewer training images than feature dims the covariance is
        rank-deficient (singular); a small diagonal term makes it
        invertible. Standard practice, not a hack.
    smooth_sigma : Gaussian blur applied to the score map (pixels of grid).
        The paper uses sigma=4 on a 56x56 map; our 8x8 map scales that to
        ~1.
    """

    def __init__(self, extractor=None, n_dims=None, random_seed=0,
                 jitter=0.01, smooth_sigma=1.0):
        self.extractor = extractor
        self.n_dims = n_dims
        self.random_seed = random_seed
        self.jitter = float(jitter)
        self.smooth_sigma = float(smooth_sigma)

        self.grid_h = self.grid_w = None   # fitted grid size (8, 8)
        self.n_features = None             # full feature count C (448 or 8)
        self.dim_indices = None            # kept dims after reduction, or None
        self.mean = None                   # (H, W, d) per-position means
        self.precision = None              # (H, W, d, d) inverse covariances
        self.n_images = 0

    # ------------------------------ fitting ---------------------------- #

    def fit(self, images, chunk_size=32):
        """Fit one Gaussian per patch position from defect-free images.

        `images` is a list of HWC float arrays in [0,1]. Statistics are
        accumulated in chunks so large training sets don't blow up memory:
        per position we accumulate the feature sum and the sum of outer
        products, then mean = sum/n and cov = E[xx^T] - mu mu^T.
        """
        if self.extractor is None:
            raise RuntimeError("fit needs an extractor (this model only holds loaded stats)")
        images = list(images)
        if not images:
            raise ValueError("fit needs at least one image")

        total = 0
        feat_sum = None    # (H, W, d)
        outer_sum = None   # (H, W, d, d)

        for start in range(0, len(images), chunk_size):
            feats = np.asarray(
                self.extractor.extract(images[start : start + chunk_size]),
                dtype=np.float64,
            )  # (n, H, W, C)
            if feat_sum is None:
                _, gh, gw, n_feat = feats.shape
                self.grid_h, self.grid_w, self.n_features = gh, gw, n_feat
                self._select_dims()
                d = self.n_dims if self.dim_indices is not None else n_feat
                feat_sum = np.zeros((gh, gw, d))
                outer_sum = np.zeros((gh, gw, d, d))
            if feats.shape[1:3] != (self.grid_h, self.grid_w):
                raise ValueError("feature grid changed mid-fit — extractor bug")
            if self.dim_indices is not None:
                feats = feats[..., self.dim_indices]  # random dimensionality reduction
            feat_sum += feats.sum(axis=0)
            outer_sum += np.einsum("nhwc,nhwd->hwcd", feats, feats)
            total += feats.shape[0]

        mean = feat_sum / total
        cov = outer_sum / total - np.einsum("hwc,hwd->hwcd", mean, mean)

        # Regularize + invert, batched over all positions at once.
        d = cov.shape[-1]
        cov += self.jitter * np.eye(d)
        self.mean = mean
        self.precision = np.linalg.inv(cov)
        self.n_images = total
        return self

    def _select_dims(self):
        """Pick the random feature subset once (paper's random reduction)."""
        c = self.n_features
        if self.n_dims is None or self.n_dims >= c:
            self.dim_indices = None
            self.n_dims = c
        else:
            rng = np.random.default_rng(self.random_seed)
            self.dim_indices = np.sort(
                rng.choice(c, size=self.n_dims, replace=False)
            ).astype(np.int64)

    # ----------------------------- scoring ----------------------------- #

    def score_features(self, features):
        """Raw extractor features (N, H, W, C) -> smoothed maps (N, H, W).

        Mahalanobis distance per position:
            d(x) = sqrt((x - mu)^T @ P @ (x - mu)),  P = Sigma^-1
        evaluated for all patches and all images with two einsums.
        """
        self._check_fitted()
        feats = np.asarray(features, dtype=np.float64)
        if feats.ndim == 3:
            feats = feats[None]
        if feats.shape[1:3] != (self.grid_h, self.grid_w):
            raise ValueError(
                f"feature grid {feats.shape[1:3]} != fitted grid "
                f"{(self.grid_h, self.grid_w)} — use the same image --size as during fit"
            )
        if feats.shape[-1] != self.n_features:
            raise ValueError(
                f"feature dim {feats.shape[-1]} != fitted {self.n_features} — "
                "you are scoring with a different extractor than you fitted with"
            )
        if self.dim_indices is not None:
            feats = feats[..., self.dim_indices]

        diff = feats - self.mean                                   # (N,H,W,d)
        tmp = np.einsum("nhwd,hwde->nhwe", diff, self.precision)   # (N,H,W,d)
        m2 = np.einsum("nhwe,nhwe->nhw", diff, tmp)                # (N,H,W)
        maps = np.sqrt(np.maximum(m2, 0.0))                        # distances >= 0

        if self.smooth_sigma > 0:
            maps = np.stack([gaussian_blur2d(m, self.smooth_sigma) for m in maps])
        return maps.astype(np.float32)

    def score_image(self, image):
        """One HWC image -> (score_map (H, W), image_score float).

        Image score = the worst (max) patch: one suspicious patch is enough
        to call the image defective. (Variant to try: top-k mean — see
        README exercises.)
        """
        if self.extractor is None:
            raise RuntimeError(
                "score_image needs an extractor; use PaDiM.load(path, extractor=...)"
            )
        feats = self.extractor.extract([image])
        maps = self.score_features(feats)
        return maps[0], float(maps[0].max())

    def _check_fitted(self):
        if self.mean is None or self.precision is None:
            raise RuntimeError("model is not fitted — call fit() or PaDiM.load() first")

    # --------------------------- persistence --------------------------- #

    def save(self, path):
        """Save as a plain .npz of float arrays — never pickle.

        A model file is data, not executable code: np.savez writes plain
        arrays and np.load(..., allow_pickle=False) refuses to run any
        embedded code, so a malicious .npz cannot execute on load.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            format_version=np.array(1),
            grid_h=np.array(self.grid_h),
            grid_w=np.array(self.grid_w),
            n_features=np.array(self.n_features),
            dim_indices=(self.dim_indices if self.dim_indices is not None
                         else np.array([], dtype=np.int64)),
            mean=self.mean,
            precision=self.precision,
            jitter=np.array(self.jitter),
            smooth_sigma=np.array(self.smooth_sigma),
            n_images=np.array(self.n_images),
        )
        return path

    @classmethod
    def load(cls, path, extractor=None):
        """Load a model saved with `save`. allow_pickle=False on purpose."""
        data = np.load(path, allow_pickle=False)  # plain arrays only, no code execution
        m = cls(extractor=extractor)
        m.grid_h = int(data["grid_h"])
        m.grid_w = int(data["grid_w"])
        m.n_features = int(data["n_features"])
        di = data["dim_indices"]
        m.dim_indices = di.astype(np.int64) if di.size else None
        m.n_dims = int(di.size) if di.size else m.n_features
        m.mean = data["mean"]
        m.precision = data["precision"]
        m.jitter = float(data["jitter"])
        m.smooth_sigma = float(data["smooth_sigma"])
        m.n_images = int(data["n_images"])
        return m
