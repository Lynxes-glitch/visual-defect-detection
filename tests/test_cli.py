import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.cli import main
from src.synthetic import defective_image, normal_image


def test_normal_only_fit_evaluate_and_score_preserve_heatmaps(tmp_path, capsys):
    rng = np.random.default_rng(0)
    category = tmp_path / "category"
    train_dir = category / "train" / "good"
    train_dir.mkdir(parents=True)
    for i in range(4):
        image = (normal_image(rng) * 255).astype(np.uint8)
        Image.fromarray(image).save(train_dir / f"{i:03d}.png")

    test_images = {
        "good": normal_image(rng),
        "blob": defective_image(rng, kind="blob"),
        "scratch": defective_image(rng, kind="scratch"),
    }
    for label, image in test_images.items():
        path = category / "test" / label / "000.png"
        path.parent.mkdir(parents=True)
        Image.fromarray((image * 255).astype(np.uint8)).save(path)

    extractor = ["--extractor", "patch-stats"]
    model = tmp_path / "model.npz"
    main(["fit", "--mvtec", "--images", str(category), "--out", str(model), *extractor])
    fit = json.loads(capsys.readouterr().out)
    assert fit["n_images"] == 4
    assert model.is_file()

    overlays = tmp_path / "evaluation"
    main(["evaluate", "--model", str(model), "--mvtec", str(category),
          "--heatmap-dir", str(overlays), *extractor])
    evaluation = json.loads(capsys.readouterr().out)
    assert evaluation["n_test"] == 3
    assert evaluation["n_good"] == 1
    assert evaluation["n_defective"] == 2
    assert evaluation["image_level_auroc"] == 1.0
    assert {p.relative_to(overlays).as_posix() for p in overlays.rglob("*.png")} == {
        "blob/000.png_heatmap.png", "scratch/000.png_heatmap.png",
    }

    photo = category / "test" / "blob" / "000.png"
    main(["score", "--model", str(model), "--images", str(photo),
          "--heatmap-dir", str(tmp_path / "score"), *extractor])
    score = json.loads(capsys.readouterr().out)
    assert score["path"] == str(photo)
    assert len(score["peak_cell"]) == 2
    evaluation_overlay = overlays / "blob/000.png_heatmap.png"
    assert Path(score["heatmap"]).read_bytes() == evaluation_overlay.read_bytes()
