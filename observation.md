# Visual Defect Detection Observation Report

**Mock inspection run on real data · 18 December 2026**

The offline Docker run fitted PaDiM on **209 good bottles** and evaluated **83 held-out photos**. Image-level AUROC was **1.000**. The run saved **63 of 63 defect overlays**, and the highest-scoring grid cell overlapped the annotated defect in **63 of 63** cases. All **10 automated tests passed**, including ONNX parity.

[Dataset and full image records](#dataset) · [Run configuration](#run-configuration) · [Results and screenshots](#results) · [Run artifacts](#run-artifacts) · [Reproduce the run](#reproduce-the-run)

## Dataset

The mock inspection used the **bottle** category from MVTec AD. The images are real benchmark photographs. The dataset was obtained from a public mirror under **CC BY-NC-SA 4.0**. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Bottle mirror](https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/bottle) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

| Folder under `data/mvtec/bottle/` | Photos | Ground-truth masks | How it was used |
|---|---:|---:|---|
| `train/good/` | 209 | — | Fitted the normal patch distributions |
| `test/good/` | 20 | — | Held-out good photos for image-level evaluation |
| `test/broken_large/` | 20 | 20 | Held-out breaks and localization checks |
| `test/broken_small/` | 22 | 22 | Held-out breaks and localization checks |
| `test/contamination/` | 21 | 21 | Held-out contamination and localization checks |
| **Total** | **292** | **63** | |

All 292 original images are 900 × 900 pixels. The pipeline resized each photo to 256 × 256 for ResNet-18. The training and test folders shared zero byte-identical files in a SHA-256 comparison. The test labels were used for AUROC and the masks were used for the localization check after scoring. The [full CSV](docs/observations/bottle-image-records.csv) lists all 292 source paths, split, label, and dimensions. Each of the 83 test rows includes its score and peak cell. Each defective test row also includes the mask, overlap result, and its generated overlay path.

## Run configuration

| Setting | Value |
|---|---|
| Image and platform | `visual-defect-detection:latest` on Linux ARM64 CPU, run with `--network none` |
| Docker image ID | `sha256:6293c7fa92b64cb562f2a6339f7280ba7cc0f4dd8f35c5b26bf5259ec8f722e1` |
| Python and image stack | Python 3.13.18, NumPy 2.5.5, Pillow 13.0.0 |
| Feature stack | PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, frozen ImageNet ResNet-18 |
| Export and test stack | ONNX 1.23.2, ONNX Runtime 1.32.0, pytest 9.2.0 |
| PaDiM settings | 8 × 8 grid, all 448 features per cell, covariance regularization 0.01, smoothing sigma 1.0 grid cell |
| Saved model | `models/observation-bottle.npz` · 98.22 MiB |

## Results

![Captured Docker run output showing the 209-image fit, scores for 83 held-out images, an individual score, ten passing tests, and ONNX parity.](docs/assets/observation-bottle-terminal.png)

*Selected fields from the captured fit, evaluation, single-photo score, tests, and ONNX check.*

| Held-out group | Images | Minimum | Median | Maximum | Peak patch overlaps mask |
|---|---:|---:|---:|---:|---:|
| Good | 20 | 4.9532 | 5.8980 | 8.7803 | — |
| Broken large | 20 | 14.6020 | 20.3390 | 26.8243 | 20/20 |
| Broken small | 22 | 10.0059 | 15.6346 | 20.4426 | 22/22 |
| Contamination | 21 | 9.2293 | 18.7161 | 34.4364 | 21/21 |
| **All defects** | **63** | **9.2293** | **18.4586** | **34.4364** | **63/63** |

The highest good score was **8.7803**, and the lowest defect score was **9.2293**. The observed gap was **0.4490**. All 1,260 good–defect pairs were correctly ordered, which explains the 1.000 AUROC. This ranking describes the held-out bottle photos. An operating threshold would require separate validation on representative line conditions.

**Individual example.** `test/broken_small/000.png` scored `10.0059` and peaked at zero-based `[row 4, column 2]`. Its standalone `score` overlay matched the one written by `evaluate`.

### Localization screenshots

![Three real MVTec bottle photos beside their PaDiM overlays and the original annotation masks. A white square outlines the peak patch, which overlaps the annotation in each example.](docs/assets/observation-bottle-localization.png)

The white box is the highest-scoring cell on the 8 × 8 map. To check all 63 defect photos, I resized each binary mask to 256 × 256 with nearest-neighbor interpolation and checked whether any annotated pixel fell inside that cell's 32 × 32 region. **All 63 met this criterion.** This rule measures coarse localization. Even one annotated pixel in the box counts as a hit, so the result gives no pixel-level boundary accuracy. The screenshots show broader highlighted areas around the masks. [MVTec images and masks](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

### Verification checks

| Check | Observed result |
|---|---|
| Dockerfile validation | `docker build --check .` completed with zero checker warnings |
| Offline pytest suite | 10 passed, zero skipped. PyTorch emitted two legacy exporter deprecation warnings. |
| Real-data fit and evaluation | A fresh model fitted on 209 normal photos scored all 83 held-out photos |
| Overlay integrity | All 63 expected defective-image PNGs existed under distinct type folders and decoded at 256 × 256 |
| Real-image ONNX parity | PyTorch versus ONNX Runtime maximum feature difference `3.69548798e-6`, within the `1e-4` tolerance |

## Run artifacts

The CSV and screenshot images are part of the documentation. The local data, generated outputs, and models are available in this workspace and can be regenerated using the commands below.

| Artifact | Location |
|---|---|
| Dataset inventory and per-image results | [bottle-image-records.csv](docs/observations/bottle-image-records.csv) |
| Fit and evaluation JSON | [fit.json](outputs/observation-bottle/fit.json) · [evaluation.json](outputs/observation-bottle/evaluation.json) |
| All 83 raw score rows | [Good](outputs/observation-bottle/scores/good.jsonl) · [Broken large](outputs/observation-bottle/scores/broken_large.jsonl) · [Broken small](outputs/observation-bottle/scores/broken_small.jsonl) · [Contamination](outputs/observation-bottle/scores/contamination.jsonl) |
| All 63 overlays | [Heatmap folders by defect type](outputs/observation-bottle/heatmaps) |
| Single-photo example | [Score JSON](outputs/observation-bottle/single-image.json) · [PNG](outputs/observation-bottle/single-image/000_heatmap.png) |
| Check logs | [pytest](outputs/observation-bottle/tests.txt) · [ONNX](outputs/observation-bottle/onnx.txt) |
| Model files | [Fitted PaDiM model](models/observation-bottle.npz) · [ONNX feature graph](models/observation-extractor.onnx) |

## Reproduce the run

Build or reuse the image from the project root. Put the bottle data under `data/mvtec/bottle`. The commands shown here write fresh results to the paths used in this report. [Docker setup](Manual.md#run-with-docker)

```bash
docker build -t visual-defect-detection:latest .
docker build --check .
mkdir -p models outputs/observation-bottle/scores
set -o pipefail

docker run --rm --network none visual-defect-detection:latest \
  -m pytest -q -rs -p no:cacheprovider | tee outputs/observation-bottle/tests.txt

run_padim() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$PWD/data:/app/data:ro" -v "$PWD/models:/app/models" -v "$PWD/outputs:/app/outputs" \
    visual-defect-detection:latest -m src.cli "$@"
}

run_padim fit --images data/mvtec/bottle/train/good --out models/observation-bottle.npz \
  | tee outputs/observation-bottle/fit.json
run_padim evaluate --model models/observation-bottle.npz --mvtec data/mvtec/bottle \
  --heatmap-dir outputs/observation-bottle/heatmaps | tee outputs/observation-bottle/evaluation.json

for kind in good broken_large broken_small contamination; do
  run_padim score --model models/observation-bottle.npz --images "data/mvtec/bottle/test/$kind" \
    > "outputs/observation-bottle/scores/$kind.jsonl"
done
run_padim score --model models/observation-bottle.npz \
  --images data/mvtec/bottle/test/broken_small/000.png \
  --heatmap-dir outputs/observation-bottle/single-image | tee outputs/observation-bottle/single-image.json
```

The real-image export uses `data/mvtec/bottle/test/good/000.png` as the parity input. The manual shows the equivalent export and comparison in Python. [Verify the ONNX extractor](Manual.md#6-verify-the-onnx-extractor)

## Data for a repeat on your own product

For a product-specific run, use one product and camera viewpoint per dataset. Supply confirmed good photos for `train/good` and a separate batch of good and defective photos under `test/good` and `test/<defect_type>`. Keep normal variations in lighting, pose, and production batch represented in both splits. Label the held-out defects and add pixel masks if you want a localization evaluation. Use a further validation batch for choosing any real accept/reject threshold. [How the data and metrics work](docs/LEARNING_GUIDE.md#1-the-problem-this-project-solves)
