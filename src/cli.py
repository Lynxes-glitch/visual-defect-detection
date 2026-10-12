"""Command line: fit / score / evaluate.

    PYTHONPATH=. python -m src.cli fit      --images data/mvtec/bottle/train/good --out models/bottle.npz
    PYTHONPATH=. python -m src.cli score    --model models/bottle.npz --images some_photo.png --heatmap-dir outputs/
    PYTHONPATH=. python -m src.cli evaluate --model models/bottle.npz --mvtec data/mvtec/bottle

Fit and evaluate print one JSON summary. Score prints one JSON line per image.
The default extractor is ResNet-18. On machines without torch, use
--extractor patch-stats to run PaDiM with simpler features.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import list_images, load_image, mvtec_test_set, mvtec_train_paths
from .extractors import build_extractor
from .padim import PaDiM, auroc, heatmap_overlay


def _save_heatmap(image, score_map, path):
    overlay = heatmap_overlay(image, score_map)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(path)


def cmd_fit(args):
    paths = mvtec_train_paths(args.images) if args.mvtec else list_images(args.images)
    images = [load_image(p, args.size) for p in paths]
    extractor = build_extractor(args.extractor)
    model = PaDiM(extractor=extractor, n_dims=args.n_dims, random_seed=args.seed)
    model.fit(images, chunk_size=args.chunk)
    out = model.save(args.out)
    print(json.dumps({
        "command": "fit",
        "n_images": len(paths),
        "extractor": extractor.name,
        "grid": [model.grid_h, model.grid_w],
        "n_features": model.n_features,
        "n_dims_used": model.n_dims,
        "model_path": str(out),
    }))


def cmd_score(args):
    model = PaDiM.load(args.model, extractor=build_extractor(args.extractor))
    target = Path(args.images)
    paths = [target] if target.is_file() else list_images(target)
    heatmap_dir = Path(args.heatmap_dir) if args.heatmap_dir else None
    if heatmap_dir:
        heatmap_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = load_image(p, args.size)
        score_map, image_score = model.score_image(img)
        row, col = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        record = {
            "path": str(p),
            "image_score": round(image_score, 4),
            "peak_cell": [int(row), int(col)],
        }
        if heatmap_dir:
            hp = heatmap_dir / f"{p.stem}_heatmap.png"
            _save_heatmap(img, score_map, hp)
            record["heatmap"] = str(hp)
        print(json.dumps(record))


def cmd_evaluate(args):
    model = PaDiM.load(args.model, extractor=build_extractor(args.extractor))
    paths, labels, types = mvtec_test_set(args.mvtec)
    scores = []
    heatmap_dir = Path(args.heatmap_dir) if args.heatmap_dir else None
    for p, label, defect_type in zip(paths, labels, types):
        img = load_image(p, args.size)
        score_map, image_score = model.score_image(img)
        scores.append(image_score)
        if heatmap_dir and label == 1:
            defect_dir = heatmap_dir / defect_type
            defect_dir.mkdir(parents=True, exist_ok=True)
            _save_heatmap(img, score_map, defect_dir / f"{p.name}_heatmap.png")
    scores = np.asarray(scores)
    counts = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    print(json.dumps({
        "command": "evaluate",
        "n_test": len(paths),
        "n_defective": int(labels.sum()),
        "n_good": int((labels == 0).sum()),
        "image_level_auroc": round(auroc(scores, labels), 4),
        "defect_types": counts,
        "score_median_good": round(float(np.median(scores[labels == 0])), 4),
        "score_median_defective": round(float(np.median(scores[labels == 1])), 4),
    }))


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--extractor", default="resnet",
                        choices=["resnet", "patch-stats"],
                        help="feature extractor (default: frozen ResNet-18)")
    common.add_argument("--size", type=int, default=256,
                        help="square image size (default 256; keep it the same "
                             "between fit and scoring)")

    p = argparse.ArgumentParser(prog="src.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", parents=[common],
                         help="fit a PaDiM model on defect-free images")
    fit.add_argument("--images", required=True,
                     help="folder CONTAINING the training PNGs (e.g. train/good)")
    fit.add_argument("--mvtec", action="store_true",
                     help="--images is an MVTec category root (find train/good inside)")
    fit.add_argument("--out", default="models/model.npz", help="output .npz path")
    fit.add_argument("--n-dims", type=int, default=None,
                     help="random dimensionality reduction, e.g. 128 (default: all)")
    fit.add_argument("--seed", type=int, default=0, help="seed for the dim reduction")
    fit.add_argument("--chunk", type=int, default=32, help="images per feature batch")
    fit.set_defaults(func=cmd_fit)

    score = sub.add_parser("score", parents=[common],
                           help="score one image or a folder of images")
    score.add_argument("--model", required=True, help=".npz model from `fit`")
    score.add_argument("--images", required=True, help="image file or folder")
    score.add_argument("--heatmap-dir", default=None,
                       help="save heatmap overlay PNGs here")
    score.set_defaults(func=cmd_score)

    ev = sub.add_parser("evaluate", parents=[common],
                        help="image-level AUROC on an MVTec category test split")
    ev.add_argument("--model", required=True, help=".npz model from `fit`")
    ev.add_argument("--mvtec", required=True, help="MVTec category root "
                    "(folder that contains train/ and test/)")
    ev.add_argument("--heatmap-dir", default=None,
                    help="save defective-image heatmaps in one subfolder per defect type")
    ev.set_defaults(func=cmd_evaluate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
