"""ONNX export of the fused-feature extractor + a torch/onnxruntime parity check.

Only the EXTRACTOR is exported — scoring stays in Python (plain numpy).
That split is deliberate: the neural trunk is the part worth shipping to
other runtimes, while the statistics are a few lines of numpy that are
easier to read, debug and change in Python than as a graph.

The parity check is the real deliverable: it feeds the same image through
torch and through onnxruntime and asserts the features match within
atol=1e-4. Feature drift is the failure mode that would silently poison
every downstream score, which is why it is a test, not a one-off script.

Preprocessing (resize, ImageNet normalization) stays in Python too: the
exported graph consumes an already-normalized NCHW tensor and returns the
(N, 448, 8, 8) feature block.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def export_extractor(extractor, path, opset=17):
    """Export TorchBackboneExtractor's trunk to `path` as ONNX."""
    import torch

    class _FusedFeatures(torch.nn.Module):
        """Thin wrapper: normalized NCHW tensor in -> (N, 448, 8, 8) out."""

        def __init__(self, ex):
            super().__init__()
            self.ex = ex

        def forward(self, x):
            return self.ex.features_from_tensor(x)

    wrapper = _FusedFeatures(extractor).eval()
    dummy = torch.randn(1, 3, 256, 256)  # fixed-shape graph: 256x256 in, 8x8 grid out

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(opset_version=opset, input_names=["image"], output_names=["features"])
    try:
        # Prefer the classic TorchScript exporter (torch >= 2.9 needs the
        # `onnx` package for it). On older torch this works with no extras.
        torch.onnx.export(wrapper, dummy, str(path), dynamo=False, **kwargs)
    except (TypeError, ImportError, torch.onnx.OnnxExporterError):
        # Fall back to the new default (torch.export/dynamo-based) exporter,
        # which needs `onnxscript` instead.
        try:
            torch.onnx.export(wrapper, dummy, str(path), **kwargs)
        except Exception as e:
            raise RuntimeError(
                "ONNX export failed on both exporters. Install one of: "
                "`pip install onnx` (classic exporter) or `pip install onnxscript` "
                "(default exporter). Original error: " + repr(e)
            ) from e
    return path


def parity_check(extractor, onnx_path, image, atol=1e-4):
    """Compare torch features vs onnxruntime features for one image.

    `image` is an HWC float [0,1] array. Returns (ok, max_abs_diff).
    """
    import onnxruntime as ort

    x = extractor.preprocess([image])  # normalized (1, 3, H, W) torch tensor
    torch_feats = extractor.features_from_tensor(x).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_feats = sess.run(None, {"image": x.numpy()})[0]

    diff = float(np.max(np.abs(torch_feats - ort_feats)))
    return diff <= atol, diff
