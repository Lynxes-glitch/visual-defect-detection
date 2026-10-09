"""End-to-end demo on synthetic textures: fit -> score -> AUROC -> heatmaps.

Runs anywhere (numpy + pillow only): uses PatchStatsExtractor so no torch
is needed. Once MVTec AD is downloaded, do the same thing with a real
category (see README "Real data" — that is the run that produces the
honest number).

    PYTHONPATH=. python scripts/demo_synthetic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `import src`

import json

import numpy as np
from PIL import Image

from src.extractors import PatchStatsExtractor
from src.padim import PaDiM, auroc, heatmap_overlay
from src.synthetic import make_dataset


def main():
    out_dir = Path("outputs/demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    train, test, labels = make_dataset(
        n_train=24, n_test_normal=12, n_test_defective=12, seed=0
    )
    print(f"synthetic dataset: {len(train)} normal train, "
          f"{int((labels == 0).sum())} normal test, "
          f"{int((labels == 1).sum())} defective test")

    # 1) fit: learn "normal" from defect-free images only
    model = PaDiM(extractor=PatchStatsExtractor(), random_seed=0)
    model.fit(train)

    # 2) score every test image
    scores = np.array([model.score_image(img)[1] for img in test])

    # 3) one honest metric for this fixture set + the medians behind it
    auc = auroc(scores, labels)
    med_good = float(np.median(scores[labels == 0]))
    med_bad = float(np.median(scores[labels == 1]))
    print(f"fixture AUROC: {auc:.3f}   (proves the code runs — nothing about real defects)")
    print(f"score median  normal: {med_good:.3f}   defective: {med_bad:.3f}")

    # 4) save heatmap overlays: the two most suspicious + one normal image
    order = np.argsort(-scores)
    picks = [order[0], order[1], order[-1]]  # two worst, one best
    for i in picks:
        score_map, image_score = model.score_image(test[i])
        row, col = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        tag = "defective" if labels[i] == 1 else "normal"
        png = out_dir / f"heatmap_{i}_{tag}_score{image_score:.1f}.png"
        overlay = heatmap_overlay(test[i], score_map)
        Image.fromarray((overlay * 255).astype(np.uint8)).save(png)
        print(f"  image {i:2d} ({tag:9s}) score {image_score:6.2f} "
              f"peak at cell (row={row}, col={col}) -> {png}")

    print(json.dumps({
        "fixture_auroc": round(float(auc), 4),
        "median_score_normal": round(med_good, 4),
        "median_score_defective": round(med_bad, 4),
        "heatmaps": str(out_dir),
    }))


if __name__ == "__main__":
    main()
