# Visual Defect Detection (PaDiM)

Learn what *normal* production looks like from defect-free images only,
then flag defective items and show **where** the defect is. No defect
examples, no neural-network training: a frozen pretrained ResNet-18
extracts features, PaDiM fits one Gaussian per patch position over those
features, and new images are scored by Mahalanobis distance from normal.

Project 2 of the CERN prep set — a learning project. Method: PaDiM
(Defard et al., ICPR 2021, [arXiv:2011.08785](https://arxiv.org/abs/2011.08785)).

## Learning docs

| Doc | What's in it |
|---|---|
| [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) | Every concept explained from scratch: pipeline, ResNet, Gaussians, Mahalanobis distance, AUROC, ONNX — plus a file-by-file code walkthrough and a runbook. Start here. |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Linked glossary: every term, library function, paper and dataset used, with links, so you can explain the project to anyone. |

## Layout

```
src/extractors.py    feature extractors: frozen ResNet-18 (real) + numpy stand-in
src/padim.py         PaDiM core: per-patch Gaussians, Mahalanobis, heatmap, AUROC
src/dataset.py       image loading + MVTec AD folder layout
src/synthetic.py     synthetic texture images (stripes, blobs, scratches)
src/onnx_export.py   ONNX export of the extractor + parity check vs torch
src/cli.py           fit / score / evaluate commands
scripts/demo_synthetic.py   end-to-end demo before MVTec is downloaded
tests/               5 fixture tests (run anywhere) + 4 ResNet tests (need torch)
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                # 5 passed, 4 skipped (need torch)
PYTHONPATH=. python scripts/demo_synthetic.py
```

Then the real extractor (torch is a few hundred MB; ResNet weights ~45 MB
download once):

```bash
pip install torch torchvision onnxruntime onnx
python -m pytest -q                # expect: 9 passed
```

## Real data: one MVTec AD category

MVTec AD is gated by a registration form
([official page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)):
fill name/email, tick the required non-commercial checkbox, download ONE
category (bottle is a good first pick). License: CC BY-NC-SA 4.0 — fine
for personal learning, not for anything commercial. Unzip to:

```
data/mvtec/bottle/train/good/*.png
data/mvtec/bottle/test/<defect_type>/*.png
```

Fit + evaluate + heatmaps:

```bash
PYTHONPATH=. python -m src.cli fit --images data/mvtec/bottle/train/good --out models/bottle.npz
PYTHONPATH=. python -m src.cli evaluate --model models/bottle.npz --mvtec data/mvtec/bottle
PYTHONPATH=. python -m src.cli evaluate --model models/bottle.npz --mvtec data/mvtec/bottle --heatmap-dir outputs/bottle
PYTHONPATH=. python -m src.cli score --model models/bottle.npz --images path/to/photo.png --heatmap-dir outputs/
```

`evaluate` prints one JSON line with test counts and `image_level_auroc`
— quote that number, with the counts next to it. Memory note: the default
fit uses full 448-dim Gaussians on an 8x8 grid (~100 MB of covariances,
fine on most machines); if it is not fine on yours, pass `--n-dims 128`
(the paper's own random dimensionality reduction).

ONNX export + parity check (proof the export didn't silently change the
features):

```bash
PYTHONPATH=. python - <<'EOF'
from src.extractors import TorchBackboneExtractor
from src.onnx_export import export_extractor, parity_check
from src.dataset import load_image

ex = TorchBackboneExtractor()
export_extractor(ex, "models/extractor.onnx")
img = load_image("data/mvtec/bottle/test/good/000.png")
ok, diff = parity_check(ex, "models/extractor.onnx", img)
print("parity:", ok, "max diff:", diff)   # expect True, ~1e-5 or smaller
EOF
```

## Honest limits

- Fixture AUROC 1.0 proves the code runs end to end — **nothing more**.
  Only quote MVTec numbers, with test counts next to them.
- Heatmaps are qualitative evidence until scored with the official
  [MVTec evaluation code](https://www.mydrive.ch/shares/163177/45dca6b52b7453388ebe2b82e97e064b/download/439517473-1665675012/mvtec_ad_evaluation.tar.xz)
  (direct download, no form).
- Image score = worst patch. Simple and works; when one noisy patch
  dominates, try the top-k mean (exercise below).
- The PaDiM paper reports high-90s image AUROC averaged over categories
  with this exact backbone recipe; your single-category number will
  differ, and yours is the one to quote.

## Exercises

1. **Top-k mean image score**: instead of `max`, average the k hottest
   patches in `src/padim.py` (`score_image`). Does it help on your
   category?
2. **Dimensionality reduction**: fit with `--n-dims 128` vs full 448.
   Compare AUROC, file size, fit time.
3. **Second category**: fit + evaluate a second MVTec category (hazelnut?
   screw?). Where does PaDiM struggle?
4. **Stretch: PatchCore** (Roth et al., CVPR 2022,
   [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)): replace the
   Gaussians with a memory bank of nearest neighbours and compare AUROC.
5. **Your own photos**: `fit` on a plain folder of defect-free photos of
   anything, then `score` new ones. Same code, no MVTec layout needed.

## Troubleshooting

- `fit` finds no images: the path must be the folder containing the PNGs
  themselves (`train/good`), not the category root (or pass `--mvtec`).
- "feature grid ... != fitted grid": all images are resized to 256x256 by
  default; do not mix `--size` values between fit and evaluate.
- No torch on this machine: `--extractor patch-stats` keeps everything
  working with the numpy stand-in; the PaDiM code under test is identical.
- Weight download fails with `SSL: CERTIFICATE_VERIFY_FAILED` (python.org
  framework Python on macOS): either run the Python folder's
  `Install Certificates.command`, or download the weights once with curl:
  `curl -fL -o ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
  https://download.pytorch.org/models/resnet18-f37072fd.pth`
- AUROC near 0.5 on a real category: check you fitted on `train/good`
  only — fitting on images with defects teaches the model that defects
  are normal.
