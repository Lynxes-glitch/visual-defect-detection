# Visual Defect Detection Learning Guide

Start with the [learner guide](../learner.md) for an ordered explanation of the full project. Use these notes to study the equations and source code in more depth. The [execution manual](../Manual.md) provides copyable commands, the [observation report](../observation.md) records the real run, and the [reference list](REFERENCES.md) provides further reading.

## Reading order

1. [Stack, requirements, and skills](#stack-requirements-and-skills)
   - Python, NumPy, Pillow, PyTorch, torchvision, ONNX, ONNX Runtime, pytest, Docker, and the file formats.
2. [The 60-second explanation](#0-the-60-second-explanation)
3. [Problem and dataset splits](#1-the-problem-this-project-solves)
   - One-class anomaly detection, normal-only fitting, test labels, and localization masks.
4. [System architecture and data flow](#2-the-pipeline-end-to-end)
   - Image preparation, the fitter, the scorer, JSON output, and artifacts.
5. [CNN features and ResNet-18](#3-part-1--from-image-to-feature-grid)
   - [Convolution and feature maps](#31-what-a-convolutional-network-computes), [transfer learning and freezing](#32-why-frozen-pretrained-weights-transfer-learning), [layer selection](#33-which-resnet-layers-the-project-uses), [pooling and concatenation](#34-fusing-the-three-layers-into-one-grid), [ResNet and patch statistics](#35-the-two-extractors).
6. [PaDiM statistics and model storage](#4-part-2--the-statistics-the-heart-of-padim)
   - [Gaussians](#41-one-gaussian-per-position), [fitting and covariance](#42-how-theyre-actually-computed-padimfit), [Mahalanobis distance](#43-mahalanobis-distance--the-scoring-formula), [regularization](#44-regularizing-the-covariance), [matrix inversion](#45-batched-inversion), [feature selection](#46-random-dimensionality-reduction-n_dims128), [NPZ](#47-what-the-model-file-stores).
7. [Scoring, heatmaps, and evaluation](#5-part-3--scoring-and-evaluating)
   - [Map smoothing and the image score](#51-score-map-smoothing-image-score), [overlays](#52-heatmap-overlay), [AUROC and thresholds](#53-auroc--the-one-metric-from-scratch), [what the checks establish](#54-what-each-check-establishes).
8. [ONNX export and numerical parity](#6-part-4--onnx-export-and-the-parity-check)
9. [Run and validate the system](#7-the-runbook-commands--what-you-should-see)
   - [Automated tests](#71-tests), [synthetic demo](#72-synthetic-demo-no-torch-no-downloads), [real-data evaluation](#73-the-real-workflow-once-mvtec-bottle-is-downloaded), [Docker](#74-docker-image-and-container), [additional experiments](#75-whats-still-yours-to-do).
10. [Repository files and entry points](#8-file-by-file-walkthrough)
11. [Troubleshooting and common failure modes](#9-failure-modes-read-before-debugging)
12. [Glossary](#10-glossary-one-line-each-links-in-referencesmd)
13. [Practice exercises](#11-exercises-in-rough-learning-order)
14. [Explain the project to someone else](#12-explain-the-project-to-someone-else)

## Stack, requirements, and skills

| Tool or format | What it does here | Where to study it |
|---|---|---|
| Python and standard library | `argparse` defines the CLI, `pathlib` handles files, and `json` prints machine-readable results. | [CLI entry points](../src/cli.py) |
| Pillow | Loads RGB photos, resizes them, and saves the blended PNG overlays. | [Image loader](../src/dataset.py) |
| NumPy | Holds grids of features, fits Gaussian statistics, computes distances and AUROC, and stores arrays in `.npz`. It also powers the synthetic extractor. | [PaDiM implementation](../src/padim.py) |
| PyTorch and torchvision | Run tensor operations and supply the pretrained ImageNet ResNet-18. | [Feature extractors](../src/extractors.py) |
| ONNX and ONNX Runtime | Serialize the neural feature graph and independently run it for a numerical comparison with PyTorch. | [Exporter and parity check](../src/onnx_export.py) |
| pytest | Checks the model, CLI, artifact export, and agreement across runtimes. | [Tests](../tests) |
| Docker | Packages the Linux CPU environment, dependencies, and pretrained weights. Bind mounts carry data and outputs between the repository and the container. | [Dockerfile](../Dockerfile) · [Docker runbook](../Manual.md#run-with-docker) |
| JSON, PNG, NPZ, and ONNX | Store command results, visual overlays, fitted PaDiM statistics, and the portable feature graph, respectively. | [Run artifacts](../observation.md#run-artifacts) |

The base environment uses Python, NumPy, Pillow, and pytest. The real-data
configuration adds PyTorch, torchvision, ONNX, and ONNX Runtime. A local run
uses a virtual environment. A Docker run uses Docker Engine or Docker Desktop
and host folders for photos and outputs. CPU inference is sufficient for this project.
[Setup commands](../Manual.md#1-set-up-python) · [Verified environment](../observation.md#run-configuration)

Practice these skills as you work through the guide.

- **Python and CLI work**. Read a JSON result, locate its code path, and explain how an input path reaches the image loader.
- **Computer vision**. Trace RGB pixels through normalization, feature maps, pooling, and a spatial heatmap.
- **Statistics and evaluation**. Explain mean, covariance, regularization, distance, held-out data, and why AUROC measures ranking.
- **Testing and reproducibility**. Run the synthetic tests, reproduce the real-data experiment in Docker, and trace a result back to its source row and saved output.

## 0. The 60-second explanation

> We learn the appearance of defect-free parts by fitting a statistical model to their photos. A pretrained ResNet-18 turns each image into an 8 × 8 grid of features. Its weights stay fixed. At each grid position, PaDiM fits a Gaussian from the normal examples. For a new photo, we measure how unusual each patch is with Mahalanobis distance, smooth the map, and take its highest value as the image score. The heatmap shows the most unusual area. On the held-out MVTec bottle set, the image scores separated all 63 defective photos from all 20 good photos. A production accept/reject threshold would need its own validation.

The original PaDiM method combines pretrained CNN features with per-position Gaussians. This repository uses a coarse grid to fit and score on a CPU with manageable covariance storage. [PaDiM paper](https://arxiv.org/abs/2011.08785) · [Measured bottle results](../observation.md#results)

## 1. The problem this project solves

**Setting.** A factory photographs items on a production line. You get a
pile of *defect-free* photos. You must catch defective items — scratches,
dents, contamination, missing parts — but nobody can give you labeled
defect examples: real defects are rare, varied, and new kinds appear.

**Why not a normal classifier?** A classifier needs examples of every
class. With no (or few) defect examples, supervised learning is out.

**The right frame: anomaly detection / one-class classification.** Learn
a model of "normal" from negatives only; at test time, measure how badly
a new sample fits. High fit → normal; poor fit → anomaly. Two outputs
matter:

1. **Image-level score**. A numeric measure of how unusual the item looks. A calibrated threshold can turn that score into a decision.
2. **Localization map**. A grid of patch scores a human inspector can use to find the suspicious region.

**Why this works at all.** A defect is, almost by definition, a local
violation of normal appearance — a patch of the image that looks unlike
any patch ever seen at that position. So model normality *locally*, per
patch position, and defects become statistical outliers.

For this project, `train/good` supplies only defect-free fitting examples.
The `test/good` folder and the defect folders supply held-out examples and
their image-level labels. `ground_truth` provides masks for checking where
defects are in the test images. Keeping the three roles separate protects
the evaluation from leakage. An in-service threshold would be chosen from
a separate validation set with representative capture conditions.

## 2. The pipeline, end to end

![Project architecture showing the fit and score paths, shared image preparation and extraction, model file, and output artifacts.](assets/architecture.png)

```
fit (defect-free images only)              score (new images)
+-----------------------------+     +-----------------------------+
| train/good images           |     | a production image          |
+-----------------------------+     +-----------------------------+
          v                                     v
 frozen ResNet-18, layers 1-3,          same frozen extractor,
 fused to an 8x8 grid x 448 dims        8x8 grid x 448 dims
          v                                     v
 optional feature selection             same dims (stored in model)
 (subset stored in the model)                     |
          v                                     v
 per-patch Gaussian:                    Mahalanobis distance per patch
 mean + precision per position          = "how many standard
          |                              deviations from normal"
          v                                     v
 models/<category>.npz  ------------>  score map, smoothed
 (plain arrays, never pickle)                   |
                                        +-------+--------+
                                        |                |
                                        v                v
                              image score = worst   localization heatmap
                              patch (one number)    (where the defect is)
```

Pillow decodes a photo to RGB and resizes it. NumPy represents it as
`(height, width, channels)` with values in `[0, 1]`. PyTorch batches the
images, reorders to `(batch, channels, height, width)`, and normalizes each
channel using its ImageNet mean and standard deviation. After extraction,
PaDiM receives `(batch, 8, 8, 448)` arrays with channels last.

Use the same image size and extractor for fitting and scoring. Both
run a forward pass through the frozen network. Only the patch statistics
are learned from the bottle training images.

## 3. Part 1 — from image to feature grid

### 3.1 What a convolutional network computes

A convolutional layer slides small filters over the image. Early layers
learn edge/color detectors; deeper layers combine them into textures,
then object parts. Each layer's output is a **feature map**: a grid where
each cell holds that filter's response at that location. "Convolution"
here is really cross-correlation; the spatial grid structure is what we
exploit — the network keeps *where* things are, not just *what* is there.

Key shape rules for ResNet-style nets with a 256x256 RGB input:

| Stage | Output shape | Why |
|---|---|---|
| image | 3 x 256 x 256 | RGB, resized to 256 |
| conv1 (stride 2) | 64 x 128 x 128 | stride = step size; 2 → halves resolution |
| maxpool (stride 2) | 64 x 64 x 64 | keeps the strongest response per window |
| layer1 | 64 x 64 x 64 | residual block group 1 |
| layer2 (stride 2) | 128 x 32 x 32 | more channels, less space |
| layer3 (stride 2) | 256 x 16 x 16 | more channels, less space |
| layer4 | 512 x 8 x 8 | *not used* (see below) |

Each activation can depend on a region of the input called its
**receptive field**. Deeper layers see larger regions. An overlay cell
represents a location on the pooled grid, while its features can depend
on pixels outside that cell's display box.

### 3.2 Why frozen pretrained weights (transfer learning)

**Transfer learning** reuses features learned on one dataset for a new
task. ImageNet weights provide features for textures, edges, and object
parts. This project keeps those weights fixed during the bottle fit.

- `net.eval()` — switches batch-norm layers to use fixed running
  statistics instead of batch statistics (important: with `fit`'s small
  batches, batch statistics would make features wobble between calls).
- `p.requires_grad_(False)` — marks every parameter non-trainable.
- `torch.no_grad()` — during the forward pass, don't even build the
  autograd graph. Faster, less memory, and it makes "no training happens
  here" structural, not just customary.

### 3.3 Which ResNet layers the project uses

Layer 1 provides fine texture features. Layers 2 and 3 add features with
more context and broader receptive fields. The combined channel counts are
64 + 128 + 256 = **448 features per patch**. The extractor stops after
layer 3, before the final classification stages.

### 3.4 Fusing the three layers into one grid

The three outputs have different spatial sizes (64 × 64, 32 × 32, 16 × 16).
This implementation uses **adaptive average pooling** to resize each map
to 8 × 8. Concatenating the channels produces `8 × 8 × 448`. The smaller
grid reduces memory use and gives a coarser map than the denser PaDiM
paper implementation. [PaDiM paper](https://arxiv.org/abs/2011.08785)

So one image becomes **64 patches, each described by 448 numbers**.
Think of it as a spreadsheet: 64 rows (patch positions), 448 columns
(feature dims).

At full dimension, one 448 × 448 matrix of float64 values takes about
1.53 MiB. Across 64 positions, one such array takes about 98 MiB. The
full model stores this inverse-covariance array plus the means and metadata.
Fitting needs additional memory for accumulation and inversion. §4.6
shows how feature selection changes this cost.

### 3.5 The two extractors

`src/extractors.py` has two interchangeable implementations of the same
contract — `extract(list_of_images) -> (N, 8, 8, C)`:

- **TorchBackboneExtractor** (C=448): the real one, as above.
- **PatchStatsExtractor** (C=12): pure numpy — per-patch channel means,
  stds, and gradient magnitudes. No torch needed. It exists so tests and
  the demo run on any machine, and so you can see that *PaDiM itself is
  extractor-agnostic*: the statistics in `src/padim.py` never know or
  care what produced the features.

The CLI defaults to ResNet; `--extractor patch-stats` switches. The one
rule: **fit and score must use the same extractor** (the model stores the
feature count and refuses mismatches).

## 4. Part 2 — the statistics (the heart of PaDiM)

### 4.1 One Gaussian per position

Take position (row 4, col 1) of the grid — the patch that always covers,
say, the same 32x32 pixels of the bottle neck. Across N defect-free
images, that position sees N feature vectors of 448 dims. PaDiM models
them as a **multivariate Gaussian** with:

- **mean** μ — the average normal appearance of that patch. (448 numbers)
- **covariance** Σ records how pairs of features vary together. It is a
  448 × 448 matrix. The diagonal entries are variances and the off-diagonal
  entries are covariances. Positive covariance means two features tend to
  move in the same direction around their means.

Why a Gaussian? It's the simplest distribution that captures both
"typical value" and "spread + correlation", and it makes the scoring
step (§4.3) a closed-form formula. Why *per position*? Because normality
is position-dependent: the bottle cap area always looks a certain way;
the same texture elsewhere might be odd. One global Gaussian would
average this away and miss subtle local defects.

There is a subtlety about the diagonal: image patches are smooth, so
neighboring *positions* are correlated. The paper's answer (and ours) is
to ignore it at fit time and handle it at score time by **Gaussian
smoothing** the score map (§5.1).

### 4.2 How they're actually computed (`PaDiM.fit`)

For each position we need the mean and the covariance of N vectors:

- mean: `E[x]` — accumulate `sum(x)`, divide by N.
- covariance: `E[(x-μ)(x-μ)^T]` — expand to `E[x x^T] - μ μ^T`
  (outer-product form), so we can accumulate `sum(x x^T)` in the same
  single pass, without storing all N feature vectors.

The code adds feature vectors with `sum(axis=0)`. It uses `np.einsum`
with `"nhwc,nhwd->hwcd"` to sum their outer products at each position.
Feature extraction runs in batches. The CLI currently loads the resized
training images into memory before fitting. The measured bottle NPZ is
98.22 MiB and stores the means and precision matrices.

### 4.3 Mahalanobis distance — the scoring formula

For a new image, extract features; at each position compare the feature
vector x to that position's Gaussian. The natural question is not "how
far?" (Euclidean) but "**how many standard deviations away, accounting
for correlations?**" That's the Mahalanobis distance:

```
d(x) = sqrt( (x - μ)^T  Σ⁻¹  (x - μ) )
```

For one feature, this reduces to absolute distance from the mean divided
by the standard deviation. For example, a value of `0.70` is two standard
deviations from a mean of `0.50` with a standard deviation of `0.10`.
With multiple features, Σ⁻¹, the **precision matrix**, also accounts for
how features move together. If two features normally rise together, a
patch where one rises and the other falls can score highly even when each
individual value looks plausible. The fit inverts the covariance once and
stores the precision matrix because every score uses it.

### 4.4 Regularizing the covariance

Two reasons, one statistical and one blunt:

1. **Rank deficiency.** The sample covariance of N points in d
   dimensions has rank at most N-1. Our fixture tests fit 8 images with
   12-dim features → rank ≤ 7 < 12 → Σ is singular, Σ⁻¹ doesn't exist.
   Even on real MVTec categories (209 bottle images) with full 448-dim
   features, 209 < 448. The matrix *will* be singular in practice.
2. **Numerical safety.** Even when invertible, near-singular directions
   produce explosively large inverse entries.

Adding `jitter * I` (here 0.01 on the diagonal) makes the matrix
positive definite and invertible. This is standard Tikhonov/ridge-style
regularization — the same trick as adding a constant to variance so you
never divide by zero. It slightly shrinks distances along rare
directions, which is exactly the behavior you want (don't scream about
directions you barely observed).

### 4.5 Batched inversion

`np.linalg.inv(cov)` on an (8, 8, 448, 448) array inverts all 64
position matrices in one broadcast call — no Python loop needed.

### 4.6 Random dimensionality reduction (`n_dims=128`)

Keep a **random subset** of the 448 feature dims (chosen once with a
seed, applied identically at fit and score, stored inside the model
file). Why:

- Memory: covariance storage is O(d²) per position. d=448 → ~103 MB of
  accumulators on an 8x8 grid; d=128 → ~8 MB. On the paper's 56x56 grid,
  448 dims would need multiple GB — the reduction is what makes PaDiM
  fit in ordinary RAM.
- Score behavior can change when you keep different features. Compare
  AUROC, fit time, and file size using the same test split, as in the
  [dimensionality reduction exercise](../README.md#exercises).

### 4.7 What the model file stores

`PaDiM.save` writes a `.npz` file containing **plain arrays only**:
mean, precision, chosen dim indices, grid size, jitter/smoothing
settings, image count. `PaDiM.load` reads it with
`np.load(..., allow_pickle=False)`.

That flag matters: Python's pickle format can execute arbitrary code on
load. A model file that runs code when loaded is a security hole — model
files get shared, emailed, downloaded. npz + allow_pickle=False makes a
model file *data*, never executable. (np.savez only ever pickles if you
hand it object-dtype arrays; we never do.)

## 5. Part 3 — scoring and evaluating

### 5.1 Score map, smoothing, image score

`PaDiM.score_features` computes the Mahalanobis distance at all 64
positions with two NumPy `einsum` calls. Gaussian smoothing with
`smooth_sigma=1.0` spreads each raw distance to nearby cells, which
reduces isolated spikes and can broaden a small defect. The implementation
uses two one-dimensional passes, one for each grid axis.

The highest value on the smoothed map is the **image score**, and its
position is the **peak cell**. This score is the value used to rank photos
for AUROC. A top-k mean is an experiment for reducing sensitivity to a
single high-scoring cell. [Project exercises](../README.md#exercises)

### 5.2 Heatmap overlay

`heatmap_overlay` rescales each photo's score map to `[0, 1]`, upsamples
it to image size with bilinear interpolation, and blends a color map over
the photo. Cooler and warmer colors indicate lower and higher scores
within that photo. Compare numeric image scores across photos. Inspect the
binary masks separately when evaluating localization. [Observation screenshots](../observation.md#localization-screenshots)

### 5.3 AUROC — the one metric, from scratch

The ROC curve plots the true-positive rate against the false-positive
rate as the score threshold changes. **AUROC** is the area under that
curve. It also equals the probability that a randomly chosen defective
photo outranks a randomly chosen good photo, with ties counting as half.

- AUROC 1.0 means perfect ranking on the evaluated sample. AUROC 0.5
  corresponds to a chance-level ranking.
- Computed as a rank statistic (Mann-Whitney U): rank all scores, and
  `AUC = (sum of positive ranks − n_pos(n_pos+1)/2) / (n_pos·n_neg)`.
  Ties share the average rank. Our `auroc()` in `src/padim.py` is ~15
  readable lines instead of an sklearn import — read it, it's the whole
  definition.
- Worked example: scores [0.1, 0.2, 0.8, 0.9], labels [0, 0, 1, 1].
  Ranks 1-4; positives hold ranks 3,4 → (7 − 3)/4 = 1.0. Now flip one:
  scores [0.1, 0.4, 0.35, 0.9], labels [0, 1, 1, 0] → positives rank
  2,3 → (5 − 3)/4 = 0.5 — chance, because each positive beats exactly
  one negative.

Report AUROC with the category and test counts. Precision, recall, and
false alarms at an operating point depend on a chosen threshold. Choose
that threshold using separate validation images and the cost of missed
defects and unnecessary rejects.

### 5.4 What each check establishes

| Check | What you can say |
|---|---|
| Synthetic fixtures | The fitting and scoring mechanics work on controlled inputs with known labels. |
| MVTec image-level AUROC | The score ranks defects versus good photos in the named, held-out category. |
| Peak patch overlap | The most anomalous grid cell touches the annotated region. The observation report defines and measures this coarse check. |
| Pixel-level evaluation | A metric on raw anomaly maps and annotation masks can quantify localization at pixel granularity. |

The observation run found 1.000 image-level AUROC and peak patch overlap
on all 63 defect photos. Production threshold selection requires a
separate validation step. [Full results and methodology](../observation.md#results)

## 6. Part 4 — ONNX export and the parity check

**ONNX** is a format for portable computation graphs. A compatible
runtime can execute the exported graph. The opset sets the version of
the graph's operations, such as convolutions and concatenation.

This export contains the ResNet feature extractor. It accepts a normalized
`1 × 3 × 256 × 256` tensor and returns `1 × 448 × 8 × 8`. Image preparation
and statistical scoring stay in Python. ONNX Runtime feeds the same input
through the exported graph as PyTorch. The parity check passes when the
largest absolute difference between their features is at most `1e-4`.
The real bottle image produced a difference of `3.70e-6` in Docker.
[Exporter implementation](../src/onnx_export.py) · [Verification evidence](../observation.md#verification-checks)

## 7. The runbook (commands + what you should see)

Run from the project root with the virtual environment activated. The
synthetic demo output below was recorded on macOS arm64 with Python 3.13.
See the [manual](../Manual.md) for setup and the verified bottle run.

### 7.1 Tests

```bash
python -m pytest -q
#   base dependencies:           6 passed, 4 skipped
#   ResNet and ONNX installed:  10 passed
```

The 4 ResNet tests cover the things that could silently break: grid
shape (1, 8, 8, 448), features actually responding to a defect,
save/load roundtrip through npz, and ONNX parity at atol 1e-4.
The base suite includes a CLI test that checks fit, evaluate, score, and
heatmap export when different defect folders reuse a filename.

### 7.2 Synthetic demo (no torch, no downloads)

```bash
PYTHONPATH=. python scripts/demo_synthetic.py
```

Measured output:

```
fixture AUROC: 1.000
score median  normal: 0.179   defective: 0.935
  image 23 (defective) score   2.30 peak at cell (row=4, col=1)
  ...
```

### 7.3 The real workflow (once MVTec bottle is downloaded)

```bash
PYTHONPATH=. python -m src.cli fit --images data/mvtec/bottle/train/good --out models/bottle.npz
PYTHONPATH=. python -m src.cli evaluate --model models/bottle.npz --mvtec data/mvtec/bottle
PYTHONPATH=. python -m src.cli evaluate --model models/bottle.npz --mvtec data/mvtec/bottle --heatmap-dir outputs/bottle
```

Measured on a synthetic category in the same layout (16 train, 13 test):
`fit` reports grid [8, 8], 448 features; `evaluate` printed
`image_level_auroc: 1.0` with `n_test: 13, n_defective: 9`; the model
file was about 98 MiB. The verified bottle run fit 209 good images and
reached 1.000 image-level AUROC on 83 held-out images (20 good and 63
defective across 3 defect types). Quote your measured AUROC with the test counts.

### 7.4 Docker image and container

The **image** is the built package containing Linux, Python, the
application, dependencies, and cached ResNet weights. The **container** is
a running or completed instance of that image. The default command runs
the synthetic demo and exits. For real data, a read-only bind mount gives
the container access to the dataset. Writable mounts persist the model and
outputs in the project folder. The test suite and bottle dataset both ran
with container networking disabled. [Docker commands](../Manual.md#run-with-docker)

### 7.5 What's still yours to do

1. Register at the MVTec AD page and download **one category** (bottle).
   License CC BY-NC-SA 4.0: personal learning OK, commercial use not.
2. Run §7.3. Look at 2-3 heatmaps: does the peak land on the visible
   defect? Save those PNGs as evidence.
3. (Stretch) Run the official MVTec evaluation code on your score maps
   for a measured pixel-level number.

## 8. File-by-file walkthrough

| File | Read it for | Key contents |
|---|---|---|
| `src/extractors.py` | The extractor contract (§3.5) | `PatchStatsExtractor` (numpy block stats via `np.add.reduceat`), `TorchBackboneExtractor` (`preprocess` / `features_from_tensor` / `extract`), `build_extractor` factory |
| `src/padim.py` | §4-5, the heart | `gaussian_blur2d` (separable, numpy-only), `_average_ranks` + `auroc` (rank formula), `PaDiM.fit` (einsum accumulators), `.score_features` (batched Mahalanobis), `.save/.load` (npz, allow_pickle=False), `heatmap_overlay` |
| `src/dataset.py` | Data plumbing | `list_images`/`load_image` (resize to 256, [0,1] floats), MVTec layout readers `mvtec_train_paths`/`mvtec_test_set` |
| `src/synthetic.py` | Where fixture images come from | stripe texture + blob/scratch/missing-stripe defects, deterministic via `np.random.default_rng` |
| `src/onnx_export.py` | §6 | `export_extractor` (TorchScript exporter with dynamo fallback), `parity_check` (torch vs onnxruntime) |
| `src/cli.py` | Everything wired together | `fit` and `evaluate` print one JSON summary. `score` prints one JSON line per image. |
| `scripts/demo_synthetic.py` | The pipeline in miniature | fit → score → AUROC → heatmap PNGs |
| `tests/test_fixtures.py` | Behavior without torch | shapes, separation (AUROC 1.0), save/load, AUROC unit checks |
| `tests/test_cli.py` | End-to-end CLI behavior | Normal-only fit, labeled evaluation, single-image scoring, and distinct heatmaps for repeated filenames |
| `tests/test_resnet.py` | The silent-failure guards | grid shape, defect response, roundtrip, ONNX parity |
| `Dockerfile` | Reproducible CPU execution | Python base image, CPU wheels, cached weights, and default demo command |

Design details worth noticing while reading:

- `conftest.py` puts the repo root on `sys.path` so `import src...` works
  wherever pytest is launched from.
- CLI output is one JSON object per line — greppable, loggable.
- Error messages tell you the *fix*, not just the failure ("use the same
  --size as during fit").
- The model checks the feature count and grid shape. Consistent
  preprocessing, input resolution, and extractor settings remain the
  caller's responsibility.

## 9. Failure modes (read before debugging)

1. **Different scoring settings**. Fit and score with the same
   `--extractor` and `--size`. Both extractors can still emit an 8 × 8 grid
   when the input size changes, so a shape check alone cannot catch that mismatch.
2. **Defective images mixed into the fit**. The learned normal distribution
   can include those defects. Fit using confirmed good photos.
3. **Rank-deficient covariance** → without jitter, inversion explodes.
   Already handled (jitter=0.01); understand it, don't remove it (§4.4).
4. **One noisy patch dominating the image score** → try top-k mean
   (exercise 1).
5. **SSL CERTIFICATE_VERIFY_FAILED** downloading ResNet weights
   (python.org Python on macOS) → run `Install Certificates.command`, or
   use the Docker image, which includes the weights.
6. **ONNX export errors on torch ≥ 2.9** → the classic exporter needs
   `pip install onnx`; the fallback needs `onnxscript`. The code tries
   both and tells you.
7. **Using fixture results to assess performance**. Use held-out photos
   from the product category for a performance estimate.

## 10. Glossary (one line each; links in REFERENCES.md)

Anomaly detection · one-class classification · transfer learning ·
frozen backbone · ResNet-18 · residual block · batch norm · eval mode ·
feature map · receptive field · adaptive average pooling · patch
embedding · multivariate Gaussian · mean · covariance matrix · precision
matrix · Mahalanobis distance · regularization/jitter · rank deficiency ·
random dimensionality reduction · score map · Gaussian blur · image
score · top-k mean · AUROC · ROC curve · Mann-Whitney U · tie-corrected
ranks · heatmap · jet colormap · bilinear interpolation · ONNX · opset ·
onnxruntime · parity check · npz · allow_pickle · pickle deserialization
risk · einsum · outer product · broadcasting · MVTec AD · CC BY-NC-SA.

## 11. Exercises (in rough learning order)

1. **Trace one number.** Load a fitted model, extract features from one
   photo, apply the stored feature indices if present, and use its patch
   means and precision matrices to compute distances. Smooth the complete
   map and take its maximum to reproduce the CLI image score.
2. **Top-k mean image score** in `score_image`. Re-run `evaluate`.
   Better or worse?
3. **`--n-dims 128` vs full 448**: compare AUROC, model file size, fit
   time on the same category.
4. **Second category** (hazelnut, screw...): where does PaDiM struggle?
   (Structural/logical defects are its known weakness — see PatchCore.)
5. **Official pixel-level evaluation** of your heatmaps.
6. **Stretch: PatchCore** — replace the Gaussians with a nearest-
   neighbor memory bank of patch features; compare AUROC on the same
   category.
7. **Explain it**: give someone the 60-second pitch (§0), then draw the
   pipeline diagram from memory. If a box is fuzzy, reread that section.

## 12. Explain the project to someone else

**Trace a real result.** Follow `broken_small/000.png` from `cmd_score`
through `load_image`, `TorchBackboneExtractor.extract`, and
`PaDiM.score_image`. The full 8 × 8 map is smoothed before its maximum of
`10.0059` is read out. The maximum is at zero-based `(4, 2)`, which
corresponds to resized rows `128–159` and columns `64–95`. The overlay
shows that patch near the chip on the bottle rim. [Photo, overlay, and annotation](../observation.md#localization-screenshots)

| If someone asks | A short answer you can give |
|---|---|
| What exactly did you train? | I fit 64 regularized Gaussian distributions to features from 209 normal photos. The ResNet weights stayed fixed. |
| Why keep a Gaussian at each location? | Visual appearance changes across an object. The rim and center of a bottle have different normal textures. |
| Why use Mahalanobis distance? | It accounts for both the expected variation of each feature and how features vary together. |
| What proved the pipeline works? | Ten automated checks passed, then a separate Docker run ranked 63 defective and 20 good real photos with 1.000 image-level AUROC. The peak patch touched the mask for all 63 defects. |
| What would you validate before deploying? | Capture representative photos from the real line, choose a threshold on separate validation data, and measure false rejects, missed defects, and the required localization accuracy. |
| What part is portable through ONNX? | The feature extractor. To reproduce scores elsewhere, keep the same preprocessing, saved PaDiM statistics, distance calculation, and smoothing. |

For a short walkthrough, show the architecture first. Then use the single
bottle example to explain the score and overlay, and finish with the
held-out counts and what they establish. [Architecture](../README.md#system-architecture) · [Benchmark evidence](../observation.md#results)
