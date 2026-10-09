"""Feature extractors: turn an image into a grid of patch feature vectors.

An extractor is the only part of PaDiM that touches a neural network, and
it is frozen: it never trains (no gradients anywhere). Everything
downstream (src/padim.py) is plain numpy statistics over whatever grid of
features the extractor emits.

Contract for every extractor
----------------------------
    extract(images) -> np.ndarray of shape (N, GRID, GRID, n_features)

where `images` is a list of HWC (height, width, channels) float arrays in
[0, 1], RGB. Two implementations:

* TorchBackboneExtractor — the real one. Frozen ResNet-18 pretrained on
  ImageNet; features from layers 1-3 are pooled to a common 8x8 grid and
  concatenated to 448 dims per patch (64 + 128 + 256).
* PatchStatsExtractor — a numpy stand-in (mean/std/gradient stats per
  patch) so fixtures, tests and the demo run on machines without torch.
  Same contract, same 8x8 grid, only the features are simpler.
"""
from __future__ import annotations

import numpy as np

# Both extractors emit an 8x8 grid: 256x256 input -> 32x32-pixel patches.
# A small grid keeps the per-position covariances tiny (see docs/LEARNING_GUIDE.md).
GRID = 8


class PatchStatsExtractor:
    """numpy-only stand-in extractor (no torch required).

    12 features per patch: per-channel mean (3), per-channel std (3),
    mean |horizontal gradient| (3), mean |vertical gradient| (3).

    Deterministic and dependency-free: good for smoke tests and the
    synthetic demo. A bright blob or a scratch changes the local mean,
    std or gradient a lot, which is exactly what PaDiM needs to see.
    """

    name = "patch-stats"
    n_features = 12

    def extract(self, images):
        feats = np.stack([self._single(np.asarray(im, dtype=np.float32)) for im in images])
        return feats.astype(np.float32)

    # ------------------------------------------------------------------ #
    def _single(self, img):
        h, w, c = img.shape

        # Block edges: where each of the GRID x GRID cells starts on each axis.
        # np.add.reduceat(a, starts, axis=k) sums each [starts[i], starts[i+1])
        # segment, with the last segment running to the end of the array.
        row_starts = np.linspace(0, h, GRID + 1).astype(int)[:-1]
        col_starts = np.linspace(0, w, GRID + 1).astype(int)[:-1]

        def cell_counts(starts, total):
            """Number of pixels per cell (last cell absorbs any remainder)."""
            ends = np.append(starts[1:], total)
            return (ends - starts).astype(np.float32)

        n_r = cell_counts(row_starts, h)[:, None]           # (8, 1)
        n_c = cell_counts(col_starts, w)[None, :]           # (1, 8)
        outer = (n_r * n_c)[..., None]                      # (8, 8, 1) pixels per cell

        # Per-cell mean and std of each channel.
        sum1 = np.add.reduceat(img, row_starts, axis=0)     # (8, w, c)
        sum1 = np.add.reduceat(sum1, col_starts, axis=1)    # (8, 8, c)
        mean = sum1 / outer

        sum2 = np.add.reduceat(img ** 2, row_starts, axis=0)
        sum2 = np.add.reduceat(sum2, col_starts, axis=1)
        var = np.maximum(sum2 / outer - mean ** 2, 0.0)     # E[x^2] - mean^2, clipped >= 0
        std = np.sqrt(var)

        # Per-cell mean |gradient| (first differences between neighbours).
        gx = np.abs(np.diff(img, axis=1))                   # (h, w-1, c)
        gy = np.abs(np.diff(img, axis=0))                   # (h-1, w, c)
        mgx = np.add.reduceat(np.add.reduceat(gx, row_starts, axis=0), col_starts, axis=1) / outer
        mgy = np.add.reduceat(np.add.reduceat(gy, row_starts, axis=0), col_starts, axis=1) / outer

        return np.concatenate([mean, std, mgx, mgy], axis=-1).astype(np.float32)


class TorchBackboneExtractor:
    """Frozen ResNet-18 (ImageNet weights), layers 1-3 fused into one grid.

    Why layers 1-3 (the PaDiM paper's recipe): shallow layers keep
    texture/edge information that still describes *patches*, while very
    deep layers become specialized for whole-object classification. The
    three layers output 64, 128 and 256 channels = 448 features per patch.

    Spatial alignment: with a 256x256 input, layer1 gives 64x64, layer2
    32x32, layer3 16x16. Adaptive average pooling squeezes all three to
    the same 8x8 grid so they can simply be concatenated channel-wise.
    (The paper instead upsamples everything to the largest map; pooling is
    the cheaper variant and keeps the covariance matrices small.)
    """

    name = "resnet18-imagenet"
    n_features = 448  # 64 (layer1) + 128 (layer2) + 256 (layer3)

    def __init__(self):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self.torch = torch
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.eval()  # eval mode: freeze batch-norm running statistics
        for p in net.parameters():
            p.requires_grad_(False)  # frozen: nothing here ever trains
        self.net = net
        # ImageNet normalization constants (torchvision's default recipe).
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    # ---- two building blocks, reused by extract() and the ONNX wrapper ----

    def preprocess(self, images):
        """HWC [0,1] float arrays -> normalized NCHW float32 tensor."""
        x = self.torch.from_numpy(np.stack(images).astype(np.float32))
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW (torch wants channels first)
        return (x - self._mean) / self._std

    def features_from_tensor(self, x):
        """Normalized NCHW tensor -> (N, 448, 8, 8) feature tensor. No grad."""
        torch = self.torch
        net = self.net
        with torch.no_grad():  # inference only; never build a graph
            x = net.conv1(x)
            x = net.bn1(x)
            x = net.relu(x)
            x = net.maxpool(x)
            f1 = net.layer1(x)  # (N,  64, H/4,  W/4)
            f2 = net.layer2(f1)  # (N, 128, H/8,  W/8)
            f3 = net.layer3(f2)  # (N, 256, H/16, W/16)
            pool = torch.nn.functional.adaptive_avg_pool2d
            f1 = pool(f1, (GRID, GRID))
            f2 = pool(f2, (GRID, GRID))
            f3 = pool(f3, (GRID, GRID))
            return torch.cat([f1, f2, f3], dim=1)  # (N, 448, 8, 8)

    def extract(self, images):
        x = self.preprocess(images)
        feats = self.features_from_tensor(x)
        # back to NHWC so the numpy side sees (N, 8, 8, 448)
        return feats.permute(0, 2, 3, 1).contiguous().numpy().astype(np.float32)


def build_extractor(name):
    """Factory used by the CLI: 'resnet' (default) or 'patch-stats'."""
    key = str(name).lower()
    if key in ("patch-stats", "patchstats", "numpy"):
        return PatchStatsExtractor()
    if key in ("resnet", "resnet18", "torch"):
        return TorchBackboneExtractor()
    raise ValueError(f"unknown extractor {name!r}; use 'resnet' or 'patch-stats'")
