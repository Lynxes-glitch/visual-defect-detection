# Visual Defect Detection (PaDiM)

Learn what *normal* production looks like from defect-free images only,
then flag defective items and show **where** the defect is. No defect
examples, no neural-network training: a frozen pretrained ResNet-18
extracts features, PaDiM fits one Gaussian per patch position over those
features, and new images are scored by Mahalanobis distance from normal.

Project 2 of the prep set — a learning project. Method: PaDiM
(Defard et al., ICPR 2021, [arXiv:2011.08785](https://arxiv.org/abs/2011.08785)).

## System architecture

![Architecture of the PaDiM command-line application. Training and test images share image preprocessing and a frozen ResNet-18. Training writes Gaussian statistics to a model file. Scoring combines the features and saved model to produce anomaly scores, heatmaps, and AUROC on labeled test data. ONNX export branches from the extractor.](docs/assets/architecture.png)

The Python CLI reads local images and writes model files, JSON results, and PNG overlays.
`fit` learns the distribution of normal features from `train/good`. `score` reloads those
statistics and reports an anomaly score and the peak grid cell for each photo.
`evaluate` scores the entire held-out split and uses the folder labels to compute AUROC.
Its optional overlays are stored by defect type, so repeated source filenames stay distinct.
[Diagram source](docs/architecture.mmd)

## System design

| Component | Design and trade-off |
|---|---|
| [Image loading](src/dataset.py) | Pillow converts each photo to RGB and resizes it to 256 × 256 by default. Use the same size and extractor for fitting and scoring. |
| [Feature extraction](src/extractors.py) | The frozen ImageNet ResNet-18 contributes features from layers 1–3. Average pooling fuses them into an 8 × 8 grid with 448 features per cell. The coarse grid keeps the covariance matrices manageable and limits localization detail. The NumPy patch-statistics extractor provides the same grid interface for the lightweight demo. |
| [Model fitting and storage](src/padim.py) | PaDiM accumulates feature statistics in batches and estimates one regularized Gaussian per position. The `.npz` stores the means, inverse covariances, and any retained feature indices. The full bottle model is about 98 MiB. `--n-dims 128` trades feature detail for lower memory use. |
| [Scoring and visualization](src/padim.py) | Mahalanobis distance gives each patch an anomaly score. After smoothing, the maximum patch score becomes the image score. The overlay scales the map within each image and blends it with the resized photo. Use the numeric scores to compare images. |
| [ONNX export](src/onnx_export.py) | The graph accepts a normalized `1 × 3 × 256 × 256` tensor and emits `1 × 448 × 8 × 8` features. Python handles preprocessing and PaDiM scoring. A parity check compares the exported features with PyTorch. |

The CLI reports continuous scores. An operational accept/reject rule would need a threshold
calibrated on representative data. Heatmap peaks indicate approximate defect locations.

## Learning docs

| Doc | What's in it |
|---|---|
| [Manual.md](Manual.md) | Setup, synthetic demo, real-data fitting and evaluation, example output, and full-workflow checks. |
| [learner.md](learner.md) | Ordered study topics, stack requirements, a worked prediction, and references for explaining the project. |
| [Detailed learning notes](docs/LEARNING_GUIDE.md) | Deeper walkthroughs of the mathematics, tensor operations, and source files. |
| [observation.md](observation.md) | Real-data mock run with screenshots, all 292 image records, scores for all 83 test photos, and Docker verification. |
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
tests/               6 base tests, including the CLI workflow, plus 4 ResNet/ONNX tests
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -rs            # base environment: 6 passed, 4 skipped
python scripts/demo_synthetic.py
```

Follow the [manual](Manual.md) to run the full suite, evaluate MVTec AD, open the overlays,
and verify ONNX export.

## Docker

Build the CPU image and run the synthetic demo, saving its overlays on your machine.

```bash
docker build -t visual-defect-detection:latest .
mkdir -p outputs/docker-demo
docker run --name visual-defect-detection --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/outputs/docker-demo:/app/outputs" \
  visual-defect-detection:latest
```

The container runs the demo and exits. Find the heatmaps in `outputs/docker-demo/demo/`.
The image includes the ResNet-18 weights and ONNX dependencies. See the
[Docker runbook](Manual.md#run-with-docker) to run the bottle benchmark and tests.

## Verified bottle benchmark

The default 448-feature model was fitted on 209 defect-free MVTec AD bottle images.
It reached **1.000 image-level AUROC** on 83 held-out images (20 good and 63 defective).
The evaluation saved 63 overlays across the three defect types. The full automated suite
passed all 10 tests. [Commands and example output](Manual.md#4-fit-and-evaluate-the-bottle-model)

## Honest limits

- Synthetic fixtures verify pipeline behavior. Report MVTec performance with its category and test counts.
- The bottle result covers one category. Testing additional categories would show how well the approach transfers.
- The overlays provide qualitative localization. Pixel-level validation requires the annotated masks and a
  localization metric. [MVTec AD evaluation resources](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- A single noisy patch can dominate the maximum image score. The top-k exercise explores an alternative.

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
