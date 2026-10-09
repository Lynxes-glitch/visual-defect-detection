"""The 5 fixture tests: need only numpy + pillow, run anywhere.

    python -m pytest -q            # 5 passed, 4 skipped (no torch yet)
"""
import numpy as np
import pytest

from src.extractors import PatchStatsExtractor
from src.padim import PaDiM, auroc
from src.synthetic import make_dataset


@pytest.fixture(scope="module")
def trained():
    """A small PaDiM model fitted on synthetic normal textures."""
    train, test, labels = make_dataset(
        n_train=8, n_test_normal=4, n_test_defective=4, seed=0
    )
    model = PaDiM(extractor=PatchStatsExtractor(), random_seed=0)
    model.fit(train)
    return model, test, labels


def test_extractor_grid_shape():
    """Extractor contract: (N, 8, 8, n_features) float features."""
    ex = PatchStatsExtractor()
    img = np.random.default_rng(0).random((256, 256, 3)).astype(np.float32)
    feats = ex.extract([img])
    assert feats.shape == (1, 8, 8, ex.n_features)


def test_score_map_shapes(trained):
    """Scoring returns an 8x8 non-negative map and a scalar image score."""
    model, test, _ = trained
    score_map, image_score = model.score_image(test[0])
    assert score_map.shape == (8, 8)
    assert isinstance(image_score, float)
    assert score_map.min() >= 0.0
    assert image_score == pytest.approx(float(score_map.max()))


def test_defect_separates_from_normal(trained):
    """On fixtures the defective images must score strictly higher: AUROC 1.0."""
    model, test, labels = trained
    scores = [model.score_image(im)[1] for im in test]
    assert auroc(scores, labels) == 1.0
    med_bad = np.median([s for s, y in zip(scores, labels) if y == 1])
    med_good = np.median([s for s, y in zip(scores, labels) if y == 0])
    assert med_bad > med_good


def test_save_load_roundtrip(tmp_path, trained):
    """save -> load gives identical scores, and the file is plain arrays."""
    model, test, _ = trained
    path = tmp_path / "model.npz"
    model.save(path)

    loaded = PaDiM.load(path)  # no extractor: scoring via score_features
    feats = model.extractor.extract([test[0]])
    m1, s1 = model.score_image(test[0])
    m2 = loaded.score_features(feats)[0]
    np.testing.assert_allclose(m1, m2, atol=1e-5)
    np.testing.assert_allclose(s1, float(m2.max()), atol=1e-5)

    # The security property under test: the file opens without pickle.
    with np.load(path, allow_pickle=False) as z:
        assert "mean" in z and "precision" in z


def test_auroc_implementation():
    """Hand-checked AUROC values, including ties (average ranks)."""
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) == 0.5      # all tied
    assert auroc([0.5, 0.3, 0.7, 0.9], [1, 0, 0, 1]) == 0.75     # 3/4 pairs right
    assert auroc([0.5, 0.5, 0.2, 0.9], [1, 0, 0, 1]) == 0.875    # tie counts 1/2
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [0, 0])  # no positives -> undefined
