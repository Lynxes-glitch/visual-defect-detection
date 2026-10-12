# Visual Defect Detection Manual

Run the synthetic demo for a quick check, or use MVTec AD bottle images to reproduce the real benchmark. Run the commands from the project root in Bash or Zsh. CPU inference is enough. See the [README](README.md#system-architecture) for the architecture and design.

## 1. Set up Python

Create the virtual environment once. On later runs, activate it with `source .venv/bin/activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.13 on macOS arm64 was used for the verification shown here. The base install includes NumPy, Pillow, and pytest.

## 2. Run the synthetic demo

```bash
python -m pytest -q -rs
python scripts/demo_synthetic.py
```

In a base-only environment, expect **6 passed and 4 skipped**. The skipped tests require the ResNet and ONNX dependencies. The demo fits on 24 synthetic normal images, scores 12 normal and 12 defective test images, and saves three example overlays in `outputs/demo/`. The terminal prints the score and peak cell for each saved image. The demo verifies the workflow on controlled fixtures.

## 3. Set up ResNet, ONNX, and the bottle dataset

```bash
python -m pip install torch torchvision onnx onnxruntime
python -m pip check
python -c 'import torch, torchvision, onnx, onnxruntime'
python -m pytest -q -rs
```

The full suite should report **10 passed with zero skips**. The first ResNet run downloads roughly 45 MB of pretrained ImageNet weights if they are absent from the local cache. The ONNX test uses the legacy PyTorch exporter and can emit deprecation warnings while passing.

Download and extract the `bottle` category. The verification used the public mirror. The dataset is released by MVTec Software GmbH under CC BY-NC-SA 4.0. [Official MVTec AD download page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Bottle mirror](https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/bottle) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Use this folder layout underneath the repository. `ground_truth/` is used when comparing overlays with the annotated defects.

```text
data/mvtec/bottle/
├── train/good/                       209 defect-free images for fitting
├── test/
│   ├── good/                          20 held-out normal images
│   ├── broken_large/                  20 defects
│   ├── broken_small/                  22 defects
│   └── contamination/                 21 defects
└── ground_truth/<defect_type>/         annotation masks
```

## 4. Fit and evaluate the bottle model

Fit on `train/good` so the saved statistics describe normal bottles. The evaluation command loads the saved model and scores all images under `test/`.

```bash
python -m src.cli fit \
  --images data/mvtec/bottle/train/good \
  --out models/bottle.npz

mkdir -p outputs/bottle
set -o pipefail
python -m src.cli evaluate \
  --model models/bottle.npz \
  --mvtec data/mvtec/bottle \
  --heatmap-dir outputs/bottle | tee outputs/bottle/evaluation.json

python -m json.tool outputs/bottle/evaluation.json
find outputs/bottle -mindepth 2 -type f -name '*_heatmap.png' | wc -l
```

![Screenshot of the bottle evaluation JSON. It shows image-level AUROC of 1.0, with 83 test images, 20 good and 63 defective.](docs/assets/bottle-evaluation.png)

The verified run fitted **209** images with the default 448 features per grid cell. The **1.000 image-level AUROC** means all 63 defective test images scored above all 20 good ones in this run. The median scores were **18.4586** for defects and **5.8980** for good images. The heatmap count command should print **63** after a fresh run.

`evaluate` saves overlays for the defective test images. Each defect type gets its own folder and each overlay includes the full source filename. For example, the overlay for `test/broken_small/000.png` is `outputs/bottle/broken_small/000.png_heatmap.png`. Use a fresh output directory when comparing runs or counting files from an older version.

## 5. Open heatmaps and score a photo

On macOS, open the benchmark overlays in Finder or open a specific PNG.

```bash
open outputs/bottle
open outputs/bottle/broken_small/000.png_heatmap.png
```

Use `score` for a single photo or a folder containing photos of the same kind of object. For this example, it writes a JSON line and saves the overlay in `outputs/bottle-example/`.

```bash
python -m src.cli score \
  --model models/bottle.npz \
  --images data/mvtec/bottle/test/broken_small/000.png \
  --heatmap-dir outputs/bottle-example
```

```json
{"path": "data/mvtec/bottle/test/broken_small/000.png", "image_score": 10.0059, "peak_cell": [4, 2], "heatmap": "outputs/bottle-example/000_heatmap.png"}
```

`peak_cell` gives the zero-based row and column of the highest-scoring patch on the 8 × 8 grid. In the examples below, the white square outlines that patch. The hottest patch overlaps the annotation in each example. The surrounding heatmap is intentionally coarse. Heatmap colors are scaled separately for each photo, so use `image_score` when comparing photos.

![Three bottle defects shown as a source photo, PaDiM heatmap, and MVTec ground-truth mask. The peak patch overlaps the mask in all three examples.](docs/assets/bottle-localization.png)

Bottle images and masks are from MVTec Software GmbH. The middle column contains generated PaDiM overlays. [MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## 6. Verify the ONNX extractor

The export takes one normalized 256 × 256 image at a time. This check compares the ONNX Runtime output with PyTorch on the same input and exits with an error if the maximum feature difference exceeds `1e-4`.

```bash
python - <<'PY'
from src.dataset import load_image
from src.extractors import TorchBackboneExtractor
from src.onnx_export import export_extractor, parity_check

extractor = TorchBackboneExtractor()
graph = export_extractor(extractor, "models/extractor.onnx")
image = load_image("data/mvtec/bottle/test/good/000.png")
ok, max_diff = parity_check(extractor, graph, image)
print(f"parity={ok}, max_abs_diff={max_diff:.3g}")
if not ok:
    raise SystemExit(1)
PY
```

The reference run printed `parity=True, max_abs_diff=6.97e-06`.

## Full-workflow checks

| Check | Passing condition |
|---|---|
| Base-only setup | `pip check` passes, six tests pass, the four optional tests skip, and the synthetic demo produces three example overlays. |
| Full automated suite | All ten tests pass with zero skips. They cover feature shapes, the frozen extractor, save/load, AUROC including ties, the CLI workflow with duplicate filenames across folders, and PyTorch/ONNX feature parity. |
| Real-data CLI workflow | Fit uses 209 good images. Evaluation reads all 83 test images and saves one readable overlay for each of the 63 defects. Scoring an individual photo returns a score, a peak cell, and an overlay. |
| Localization inspection | The peak overlaps the annotated defect in the three displayed examples, one per defect type. This check is qualitative. |

Both test configurations and the full bottle workflow passed on the verified machine. The real bottle run is a separate acceptance check because the automated fixtures use synthetic images. The reported benchmark covers one category. Pixel-level performance and any production pass/fail threshold require additional validation.

## Run with Docker

With Docker running, build the image from the repository root. The build downloads
CPU dependencies and pretrained ResNet-18 weights. Keep the dataset on your machine
and mount it when you run the benchmark.

```bash
docker build -t visual-defect-detection:latest .

mkdir -p outputs/docker-demo
docker run --name visual-defect-detection --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/outputs/docker-demo:/app/outputs" \
  visual-defect-detection:latest
```

The demo prints its scores and exits. Open `outputs/docker-demo/demo/` on your
machine to see its three PNGs. If the named container already exists, use
`docker start -a visual-defect-detection` to rerun it with its original mounts,
or `docker logs visual-defect-detection` to read its previous output.

Run the full test suite inside the same image. Expect all ten tests to pass.

```bash
docker run --rm --network none visual-defect-detection:latest \
  -m pytest -q -rs -p no:cacheprovider
```

For the real bottle workflow, put the dataset under `data/mvtec/bottle` as shown
above. The `run_padim` shell function below mounts the data read-only and writes
models and overlays to the project folders on your machine.

```bash
mkdir -p models outputs/docker-bottle
set -o pipefail
run_padim() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$PWD/data:/app/data:ro" \
    -v "$PWD/models:/app/models" \
    -v "$PWD/outputs:/app/outputs" \
    visual-defect-detection:latest -m src.cli "$@"
}

run_padim fit --images data/mvtec/bottle/train/good --out models/docker-bottle.npz
run_padim evaluate --model models/docker-bottle.npz --mvtec data/mvtec/bottle \
  --heatmap-dir outputs/docker-bottle | tee outputs/docker-bottle/evaluation.json
run_padim score --model models/docker-bottle.npz \
  --images data/mvtec/bottle/test/broken_small/000.png \
  --heatmap-dir outputs/docker-bottle-example
```

Evaluation prints JSON, saves a copy to `outputs/docker-bottle/evaluation.json`,
and groups all 63 defect overlays by type under `outputs/docker-bottle/`. The
single-image score writes its own overlay under `outputs/docker-bottle-example/`.

## Troubleshooting

- **Missing images**. Pass `train/good` to `fit --images`. To pass the category root instead, add `--mvtec` to `fit`. `evaluate --mvtec` always takes the category root.
- **Different feature dimensions or unexpectedly different scores**. Use the same `--extractor` and `--size` during fit, evaluate, and score. The defaults are `resnet` and `256`. With the base install, pass `--extractor patch-stats` to all three commands.
- **Memory constraints**. Try `--n-dims 128` on a new fit and use that model for subsequent commands. The benchmark shown here uses all 448 features. `--chunk` controls feature batch size during fitting.
- **Weight-download certificate errors on macOS**. If you used a Python.org installer, run its `Install Certificates.command`, then retry the first ResNet command.
- **AUROC close to 0.5**. Check that only defect-free photos were used for fitting and that `test/good` contains normal photos. The other test folders supply the defective labels.
