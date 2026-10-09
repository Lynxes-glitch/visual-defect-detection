# PaDiM Learning Guide — everything this project does, explained

This is the "understand it well enough to explain it" document. Read it
top to bottom once, then dip back in while reading the code. Every term
has a linked reference in [REFERENCES.md](REFERENCES.md) — the two docs
are designed to be read side by side.

Companion docs: [../README.md](../README.md) (run commands) and
[REFERENCES.md](REFERENCES.md) (linked glossary of every term, function,
paper and dataset).

---

## 0. The 60-second explanation (memorize this)

> "Industrial quality control often has no examples of defects — defects
> are rare and varied, but defect-free images are plentiful. So instead
> of training a classifier, we do the opposite: we build a statistical
> model of *normality* and flag anything that doesn't fit. A frozen,
> pretrained ResNet-18 converts each image into a grid of patch feature
> vectors. For every grid position we fit a Gaussian (mean + covariance)
> over the features seen there across defect-free training images. A new
> image is scored patch by patch with the Mahalanobis distance — how many
> standard deviations each patch is from what's normal at that spot. The
> worst patch is the image score (defective or not); the per-patch
> distances form a heatmap showing where the defect is. No training, no
> gradients — one pass of statistics."

That is PaDiM (Defard et al., ICPR 2021). Everything below is the same
story in slow motion.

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

1. **Image-level score** (one number per image): *is this item
   defective?* — the primary deliverable.
2. **Localization map** (per-patch scores): *where on the item?* — the
   supporting evidence a human inspector can check.

**Why this works at all.** A defect is, almost by definition, a local
violation of normal appearance — a patch of the image that looks unlike
any patch ever seen at that position. So model normality *locally*, per
patch position, and defects become statistical outliers.

## 2. The pipeline, end to end

```
fit (defect-free images only)              score (new images)
+-----------------------------+     +-----------------------------+
| train/good images           |     | a production image          |
+-----------------------------+     +-----------------------------+
          v                                     v
 frozen ResNet-18, layers 1-3,          same frozen extractor,
 fused to an 8x8 grid x 448 dims        8x8 grid x 448 dims
          v                                     v
 random dimensionality reduction        same dims (stored in model)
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

Two things to internalize:

- **The network never trains.** It was trained once, by someone else, on
  ImageNet, years ago. We only *run it forward* to get features. All our
  "learning" is fitting statistics — means and covariances.
- **The same extractor runs in both phases.** Fit and score must extract
  features the same way (same image size!), otherwise the statistics
  don't line up. This is the #1 cause of confusing bugs.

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

Each cell of the deeper maps "sees" a patch of the original image — its
**receptive field** grows with depth. So a cell at layer2 is a summary of
a ~50-pixel patch; that's exactly the granularity defects live at.

### 3.2 Why frozen pretrained weights (transfer learning)

Training a CNN from scratch needs millions of labeled images and GPU
days. **Transfer learning** says: features learned on ImageNet (1.2M
photos, 1000 everyday classes) — edges, textures, materials, part shapes
— transfer to almost any vision task. We take ResNet-18 with its ImageNet
weights and *freeze* it:

- `net.eval()` — switches batch-norm layers to use fixed running
  statistics instead of batch statistics (important: with `fit`'s small
  batches, batch statistics would make features wobble between calls).
- `p.requires_grad_(False)` — marks every parameter non-trainable.
- `torch.no_grad()` — during the forward pass, don't even build the
  autograd graph. Faster, less memory, and it makes "no training happens
  here" structural, not just customary.

### 3.3 Why layers 1-3 and not all four

The PaDiM paper's recipe. Layer 1 keeps fine texture (great for
surface defects); layers 2-3 add context and part structure. Layer 4 is
too abstract — it's tuned to answer "which of 1000 classes is this?" and
would wash out local defect detail. Channels: 64 + 128 + 256 = **448
features per patch**.

### 3.4 Fusing the three layers into one grid

The three outputs have different spatial sizes (64x64, 32x32, 16x16).
To combine them we must make the sizes match. The paper upsamples the
smaller ones to the largest; this project does the cheaper opposite —
**adaptive average pooling** squeezes each map to a fixed 8x8 grid
(the pooling window size is computed automatically, hence "adaptive").
Then concatenation along the channel axis gives `8 x 8 x 448`.

So one image becomes **64 patches, each described by 448 numbers**.
Think of it as a spreadsheet: 64 rows (patch positions), 448 columns
(feature dims).

Why an 8x8 grid? Memory. PaDiM stores one covariance matrix *per
position*: 448 x 448 floats ≈ 0.8 MB each (see the math in §4.6). At 8x8
= 64 positions that's ~50 MB per matrix type — ordinary. At a 32x32 grid
it would be ~1.6 GB; at the paper's 56x56 it would be ~5 GB. The paper's
own remedy for this is random dimensionality reduction (§4.6).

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
- **covariance** Σ — a 448x448 matrix recording, per pair of feature
  dims, how they vary *together*. Diagonal = variance of each feature
  (its wobble); off-diagonal = correlations (if one dim is high when
  another is high, that's a positive entry).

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

In code, both accumulations are one `np.einsum` over a chunk of images
(`"nhwc,nhwd->hwcd"` = for every position, sum the outer products of the
feature vectors). Memory: the accumulator is (8, 8, 448, 448) float64 ≈
103 MB. The measured model file `models/synthetic.npz` is 98 MB —
that's mean + precision at full 448 dims, exactly as predicted.

### 4.3 Mahalanobis distance — the scoring formula

For a new image, extract features; at each position compare the feature
vector x to that position's Gaussian. The natural question is not "how
far?" (Euclidean) but "**how many standard deviations away, accounting
for correlations?**" That's the Mahalanobis distance:

```
d(x) = sqrt( (x - μ)^T  Σ⁻¹  (x - μ) )
```

Intuition: Σ⁻¹ (the **precision matrix**) "whitens" the space — it
stretches/squashes and rotates coordinates so that, in the whitened
space, the Gaussian is a unit ball. d(x) is then just "how far outside
the unit ball is this patch", i.e., a standardized distance. A deviation
of 3 in a direction the data never varies in is screamingly anomalous; a
deviation of 3 along a naturally noisy dimension is nothing. Euclidean
distance can't tell those apart; Mahalanobis can.

Worked 2-D example: suppose feature dims are height-corr and width-corr,
and normal patches always have them moving together (strong positive
covariance). A patch with height high and width low lies *against* the
correlation direction — Mahalanobis flags it hard, Euclidean might not,
because each coordinate alone looks individually plausible.

We store the precision matrix (not the covariance) because scoring uses
Σ⁻¹ in every call; invert once at fit time.

### 4.4 The jitter (regularization) — why `cov += 0.01 * I`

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
- Statistical noise: random projection preserves distances reasonably
  (a cousin of the Johnson-Lindenstrauss lemma), and dropping noisy dims
  can even help when training sets are small.

The paper found accuracy barely moves between 100-448 dims. Exercise 2
in the README has you measure it yourself.

### 4.7 What gets saved, and why it's safe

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

Scoring (`PaDiM.score_features`) evaluates the Mahalanobis distance at
all 64 positions with two einsums — `d = sqrt(diff · P · diff)` vectorized
over positions and images. Result: an 8x8 **score map** in units of
standard deviations.

Two refinements:

- **Gaussian blur** (`smooth_sigma=1.0`): single noisy positions create
  false hotspots; neighboring positions of a true defect are usually
  warm too, so blurring firms up true defects and softens speckle. The
  paper blurs with sigma=4 on a 56x56 map; ours is scaled to the 8x8
  grid (4 × 8/56 ≈ 0.57 → we use 1.0). Implemented with a separable
  numpy kernel — two 1-D passes equal one 2-D Gaussian because the
  kernel factors.
- **Image score = worst patch** (`max` over the smoothed map). One
  clearly-bad patch is enough to reject an item — this is the number the
  AUROC is computed on. Known variant: **top-k mean** (average the k
  hottest patches) when one noisy patch dominates; that's README
  exercise 1.

### 5.2 Heatmap overlay

`heatmap_overlay` min-max-normalizes the score map, bilinearly upsamples
it to image size, colors it with a jet colormap (blue = normal, red =
anomalous) and alpha-blends it over the photo. This is *evidence for
humans*, not a metric — the honest localization number needs the
official MVTec evaluation code (see §7.4).

### 5.3 AUROC — the one metric, from scratch

**Accuracy needs a threshold; AUROC doesn't.** We don't know yet what
score counts as "defective" (that's a business decision per line), so we
measure quality across *all* thresholds at once:

> AUROC = probability that a randomly chosen defective image scores
> higher than a randomly chosen normal image.

- 1.0 = perfect separation; 0.5 = coin flip; < 0.5 = worse than flipping
  (your score is inverted).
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

**Always quote test counts next to AUROC.** AUROC on 8 images is a
Coin flip with confidence intervals; AUROC on 83 (MVTec bottle) means
something. `evaluate` prints the counts in the same JSON line for
exactly that reason.

### 5.4 The metric hierarchy (memorize this!)

1. Fixture/synthetic AUROC — proves the **code** works. Says **nothing**
   about real defects.
2. MVTec image-level AUROC with test counts — the first honest number.
   Quote this one.
3. Official pixel-level evaluation (the mydrive.ch tarball) — turns
   heatmaps into a measured localization metric. Until you run it,
   heatmaps are qualitative.

## 6. Part 4 — ONNX export and the parity check

**ONNX** is an open, runtime-independent format for neural network
graphs. Export once, run anywhere (C++, embedded, another framework)
without torch installed. An "opset" is the version of the operator
vocabulary (Conv, Concat, AdaptiveAveragePool...) the file uses.

**What we export: only the extractor.** The wrapper
`_FusedFeatures` maps a normalized NCHW tensor → (N, 448, 8, 8). Scoring
stays in Python: the statistics are a few lines of numpy that are easier
to read, debug and modify than a serialized graph. Preprocessing
(resize, ImageNet normalization) also stays in Python — the graph
consumes already-normalized input.

**The parity check is the real deliverable.** Export can silently
transpose, rescale, or mis-handle an operator; downstream every score
would be quietly wrong. `parity_check` runs the same image through torch
and through onnxruntime and asserts max |feature difference| ≤ 1e-4.
It's a pytest (`test_onnx_parity`), not a one-off script, because this
is exactly the thing that breaks silently. Measured on this machine:
parity passes, max diff ≈ 1e-5.

## 7. The runbook (commands + what you should see)

All measured on this machine (macOS arm64, Python 3.13, torch 2.15) on
23 Nov 2026. Run from the project root, venv activated.

### 7.1 Tests

```bash
python -m pytest -q
#   before torch:   5 passed, 4 skipped
#   after torch:    9 passed
```

The 4 ResNet tests cover the things that could silently break: grid
shape (1, 8, 8, 448), features actually responding to a defect,
save/load roundtrip through npz, and ONNX parity at atol 1e-4.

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
file was 98 MB. On real bottle data expect: 209 train images, 83 test
images (20 good + 63 defective across 4 defect types), AUROC somewhere
in the 90s-ish per the paper — **your** number is the one to quote, with
the counts.

### 7.4 What's still yours to do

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
| `src/cli.py` | Everything wired together | `fit` / `score` / `evaluate`, one JSON line each |
| `scripts/demo_synthetic.py` | The pipeline in miniature | fit → score → AUROC → heatmap PNGs |
| `tests/test_fixtures.py` | Behavior without torch | shapes, separation (AUROC 1.0), save/load, AUROC unit checks |
| `tests/test_resnet.py` | The silent-failure guards | grid shape, defect response, roundtrip, ONNX parity |

Design details worth noticing while reading:

- `conftest.py` puts the repo root on `sys.path` so `import src...` works
  wherever pytest is launched from.
- CLI output is one JSON object per line — greppable, loggable.
- Error messages tell you the *fix*, not just the failure ("use the same
  --size as during fit").
- The model refuses to score with a mismatched extractor or grid instead
  of producing garbage silently.

## 9. Failure modes (read before debugging)

1. **Mixed image sizes** between fit and score → "feature grid ... !=
   fitted grid". Fix: same `--size`. All sizes are 256 by default.
2. **Fitting on defective images** → AUROC ≈ 0.5 on a real category. The
   model learned your defects as normal. Fix: fit on `train/good` only.
3. **Rank-deficient covariance** → without jitter, inversion explodes.
   Already handled (jitter=0.01); understand it, don't remove it (§4.4).
4. **One noisy patch dominating the image score** → try top-k mean
   (exercise 1).
5. **SSL CERTIFICATE_VERIFY_FAILED** downloading ResNet weights
   (python.org Python on macOS) → run `Install Certificates.command`, or
   curl the .pth into `~/.cache/torch/hub/checkpoints/` (README has the
   exact command).
6. **ONNX export errors on torch ≥ 2.9** → the classic exporter needs
   `pip install onnx`; the fallback needs `onnxscript`. The code tries
   both and tells you.
7. **Expecting the synthetic AUROC to predict real performance** → it
   can't (§5.4). Only the MVTec run counts.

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

1. **Trace one number.** Run the demo; take one defective image's score
   and manually recompute its max-patch Mahalanobis distance in a REPL:
   extract features, slice dims, apply mean/precision from the loaded
   model. When you can do this, you own the method.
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
