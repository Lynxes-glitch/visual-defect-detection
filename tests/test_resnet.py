"""The 4 real-ResNet tests: need torch + torchvision (the last one also
onnxruntime). The ImageNet weights (~45 MB) download once on first run to
~/.cache/torch/hub/checkpoints.

Everything runs on CPU — PaDiM never trains a network, so a GPU would
only speed feature extraction.
"""
import importlib.util

import numpy as np
import pytest

# Skip each test individually (so a no-torch machine reports 4 skipped).
# Importing src.extractors itself is safe: torch is imported lazily there.
TORCH_OK = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not TORCH_OK, reason="torch not installed")

from src.extractors import TorchBackboneExtractor  # noqa: E402
from src.padim import PaDiM  # noqa: E402
from src.synthetic import add_blob, normal_image  # noqa: E402


@pytest.fixture(scope="module")
def extractor():
    return TorchBackboneExtractor()


def test_grid_shape_and_freeze(extractor):
    """The fused grid is (1, 8, 8, 448) and nothing is trainable."""
    img = np.random.default_rng(0).random((256, 256, 3)).astype(np.float32)
    feats = extractor.extract([img])
    assert feats.shape == (1, 8, 8, 448)
    assert all(not p.requires_grad for p in extractor.net.parameters())


def test_features_respond_to_a_defect(extractor):
    """A blob at a known location must shift the features of its patch."""
    rng = np.random.default_rng(1)
    img = normal_image(rng)
    defective = add_blob(img.copy(), rng, center=(140, 140))  # cell (row 4, col 4)

    f0 = extractor.extract([img])[0]
    f1 = extractor.extract([defective])[0]
    dist = np.linalg.norm(f0 - f1, axis=-1)  # (8, 8) feature distances per patch

    assert dist[4, 4] > 3.0 * float(np.median(dist)), (
        "the defect patch should differ far more than random noise patches"
    )


def test_resnet_padim_save_load_roundtrip(extractor, tmp_path):
    """Fit with the real extractor, save, reload, same scores."""
    from src.synthetic import make_dataset

    train, test, labels = make_dataset(
        n_train=6, n_test_normal=3, n_test_defective=3, seed=2
    )
    model = PaDiM(extractor=extractor, random_seed=0)
    model.fit(train)
    path = model.save(tmp_path / "resnet_model.npz")

    loaded = PaDiM.load(path, extractor=extractor)
    s_fit = [model.score_image(im)[1] for im in test]
    s_load = [loaded.score_image(im)[1] for im in test]
    np.testing.assert_allclose(s_fit, s_load, atol=1e-5)

    # and the learned separation carries over
    from src.padim import auroc
    assert auroc(s_load, labels) == 1.0


def test_onnx_parity(extractor, tmp_path):
    """torch vs onnxruntime features must agree within atol=1e-4."""
    pytest.importorskip("onnxruntime", reason="onnxruntime not installed")
    from src.onnx_export import export_extractor, parity_check

    img = normal_image(np.random.default_rng(3))
    onnx_path = export_extractor(extractor, tmp_path / "extractor.onnx")
    ok, diff = parity_check(extractor, onnx_path, img)
    assert ok, f"ONNX parity failed: max abs diff {diff}"
    assert diff <= 1e-4
