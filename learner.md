# Visual Defect Detection Learner Guide

## Topics in reading order

1. [The problem and the 60-second explanation](#1-the-problem-and-the-60-second-explanation)
2. [Stack, requirements, and skills](#2-stack-requirements-and-skills)
3. [Dataset, labels, and split design](#3-dataset-labels-and-split-design)
4. [System architecture and project files](#4-system-architecture-and-project-files)
5. [Image preprocessing and frozen ResNet-18](#5-image-preprocessing-and-frozen-resnet-18)
6. [PaDiM fitting, covariance, and model storage](#6-padim-fitting-covariance-and-model-storage)
7. [Mahalanobis distance, image scores, and heatmaps](#7-mahalanobis-distance-image-scores-and-heatmaps)
8. [AUROC, localization, and production thresholds](#8-auroc-localization-and-production-thresholds)
9. [ONNX export, Docker, and test coverage](#9-onnx-export-docker-and-test-coverage)
10. [Trace one real prediction](#10-trace-one-real-prediction)
11. [How to build and explain the project](#11-how-to-build-and-explain-the-project)
12. [References in reading order](#12-references-in-reading-order)

## 1. The problem and the 60-second explanation

When normal products are easy to photograph and defects are rare, you can learn what a good product looks like from good examples. This is **one-class anomaly detection**. The system gives each image a numeric anomaly score and highlights the spatial regions with the strongest anomaly response.

> I built a CPU-based visual inspection pipeline using PaDiM. A frozen ResNet-18 turns each photo into a grid of features. I fit normal feature distributions at each grid position using defect-free training photos. For a new photo, Mahalanobis distance measures how unusual each patch is relative to the normal patches at that position. The largest smoothed patch score gives the image score, and the spatial map produces the heatmap. On the MVTec bottle test set, all 63 defective photos ranked above all 20 good photos.

The network weights are pretrained on ImageNet. The fitting step learns the statistical model for the product under inspection. [PaDiM paper](https://arxiv.org/abs/2011.08785) · [Observed bottle results](observation.md#results)

## 2. Stack, requirements, and skills

| Tool | Role in this project | Skill to practice |
|---|---|---|
| Python, `venv`, and `pip` | Run the application and isolate dependencies. `argparse`, `pathlib`, and `json` handle commands, paths, and output. | Run a module, follow its arguments, and read JSON. |
| Pillow | Decode photos, convert to RGB, resize images, and save overlays. | Inspect image dimensions, channels, and interpolation. |
| NumPy | Fit and score Gaussians, calculate AUROC, and save arrays in an NPZ archive. | Read shapes and dtypes, use broadcasting, and trace array operations. |
| PyTorch and torchvision | Run CPU tensor inference and supply the pretrained ResNet-18. | Distinguish feature maps, channels, frozen parameters, and evaluation mode. |
| ONNX and ONNX Runtime | Export the neural feature graph and check its output against PyTorch. | Identify model inputs, outputs, and an acceptable comparison tolerance. |
| pytest | Check model behavior, persistence, CLI output, and numerical parity. | Understand fixtures, assertions, regression tests, and skips. |
| Docker | Package the Linux environment, libraries, and pretrained weights. | Build an image, run a container, and mount host data and output directories. |

For the synthetic demo, use Python, NumPy, Pillow, and pytest. The full local workflow adds PyTorch, torchvision, ONNX, and ONNX Runtime. Python 3.13 was verified. For Docker, use Docker Engine or Docker Desktop, a CPU-capable host, and disk space for the image, dataset, models, and overlays. The image bundles the pretrained weights. The real dataset stays in a host folder and is mounted for the run. [Installation commands](Manual.md#1-set-up-python) · [Docker commands](Manual.md#run-with-docker) · [Verified package versions](observation.md#run-configuration)

## 3. Dataset, labels, and split design

| Data | Purpose in the bottle run |
|---|---|
| `train/good/` | 209 defect-free photos for fitting one distribution at each patch position. |
| `test/good/` | 20 separate good photos for measuring image-level ranking. |
| `test/<defect_type>/` | 63 defective test photos across large breaks, small breaks, and contamination. Folder names provide the evaluation labels. |
| `ground_truth/<defect_type>/` | Pixel annotations for inspecting localization after scoring. |

Images and masks play different roles. A defect label tells evaluation whether an image is defective. A mask marks where it is defective. The model is fitted using only the first row of the table. A separate validation set is where you would select an operating threshold for a production line. [Dataset publisher](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Image loader and dataset splits](src/dataset.py) · [All image records](docs/observations/bottle-image-records.csv)

For another product, keep the object and camera viewpoint consistent within a model. Include ordinary variation in the good fitting set, and collect separate labeled good and defective examples to measure performance under the conditions that matter.

## 4. System architecture and project files

![System architecture showing shared preprocessing and ResNet feature extraction, per-position model fitting, scoring, PNG overlays, AUROC, and ONNX export.](docs/assets/architecture.png)

Both fitting and scoring pass photos through the same preprocessing and extractor. `fit` saves the patch distributions in an `.npz` file. `score` combines those saved statistics with new features to produce a score, peak grid cell, and optional PNG overlay. `evaluate` applies scoring to all labeled test images and summarizes image-level performance. ONNX export branches from the feature extractor.

| Start here | Follow this responsibility |
|---|---|
| [`src/cli.py`](src/cli.py) | Parse `fit`, `score`, and `evaluate` and connect the components. |
| [`src/dataset.py`](src/dataset.py) | Read images, discover class folders, and supply evaluation labels. |
| [`src/extractors.py`](src/extractors.py) | Implement the shared feature contract with ResNet-18 and NumPy patch statistics. |
| [`src/padim.py`](src/padim.py) | Fit, store, and score distributions. Smooth maps, blend overlays, and calculate AUROC. |
| [`src/onnx_export.py`](src/onnx_export.py) | Export and compare the neural feature graph. |
| [`src/synthetic.py`](src/synthetic.py) and [`scripts/demo_synthetic.py`](scripts/demo_synthetic.py) | Make controlled test images and run the full lightweight demonstration. |
| [`tests/`](tests/) and [`Dockerfile`](Dockerfile) | Verify and package the application. |

## 5. Image preprocessing and frozen ResNet-18

1. Pillow decodes the source image and resizes it to 256 × 256 RGB by default. NumPy holds it as `(height, width, channels)` with values in `[0, 1]`.
2. PyTorch creates a batch in `(batch, channels, height, width)` order and applies ImageNet channel normalization. The extractor uses the whole resized 256 × 256 frame, preserving the field of view for localization. Using the same preparation for fit and score keeps their features comparable.
3. A CNN layer learns filters that respond to patterns such as edges and textures. ResNet's residual blocks add a shortcut from the block input to its transformed output. In this project the pretrained weights stay fixed, the network uses evaluation mode, and extraction runs without building a gradient graph. [ResNet paper](https://arxiv.org/abs/1512.03385) · [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
4. Layers 1, 2, and 3 provide 64, 128, and 256 channels. The layers have different spatial resolutions. Adaptive average pooling brings each to 8 × 8, and concatenation produces 448 numbers at every cell. NumPy receives `(batch, 8, 8, 448)`. [Extractor code](src/extractors.py)

The lightweight extractor computes 12 color and gradient statistics per cell on the same grid. It uses the same PaDiM fitting and scoring code and makes the demo work with the base dependencies. Keep the chosen extractor and `--size` consistent for a given fitted model. PaDiM checks feature dimensions, and an input size change can still produce the same grid shape.

## 6. PaDiM fitting, covariance, and model storage

Consider a position near the bottle rim. Each good photo contributes one 448-number vector at that position. PaDiM fits a **multivariate Gaussian** there. Its **mean** describes the typical feature vector and its **covariance** describes feature variability. The covariance diagonal holds each feature's variance. The off-diagonal entries describe how pairs vary together. The system fits one Gaussian at each of the 64 positions so a normal-looking rim can differ from a normal-looking center.

The fit accumulates sums and outer products of features in batches, then estimates a covariance at each position. With 209 normal examples and 448 feature dimensions, the covariance can have rank at most 208. Adding `0.01` to its diagonal regularizes the estimate so it can be inverted. The inverse is the **precision matrix**, which the scorer uses for every photo. [PaDiM paper](https://arxiv.org/abs/2011.08785) · [Fitting and persistence code](src/padim.py)

The saved NPZ contains arrays for means, precision matrices, grid information, and any feature indices retained with `--n-dims`. Full-size covariance storage grows with the square of the feature count. The 8 × 8 grid reduces that cost and limits localization detail. A 128-feature fit is an experiment for comparing memory use, speed, and AUROC on the same split. [Detailed covariance walkthrough](docs/LEARNING_GUIDE.md#4-part-2--the-statistics-the-heart-of-padim)

## 7. Mahalanobis distance, image scores, and heatmaps

For patch feature vector `x`, compare it with the matching grid position's mean `μ` and precision matrix `P`.

```text
d(x) = sqrt((x - μ)ᵀ P (x - μ))
```

In one dimension this is an absolute z-score. In multiple dimensions the precision matrix accounts for both variance and relationships between features. For example, if two features usually rise together, a patch where one rises and the other falls can have a large distance even when the individual values look plausible.

The scorer computes 64 distances and smooths them over the grid. The maximum of the smoothed map becomes the image score and its position becomes the peak cell. The overlay scales the map within the photo, upsamples it, and blends it with the image. Warmer colors show higher scores within that photo. Use the numeric image scores to compare photos. [Scoring and overlay code](src/padim.py)

## 8. AUROC, localization, and production thresholds

An ROC curve shows the true-positive rate and false-positive rate as a score threshold moves. **AUROC** is the area under that curve. You can also read it as the chance that a randomly chosen defective image scores higher than a randomly chosen good one, with ties counted as half. On this bottle run, the highest good score was `8.7803` and the lowest defective score was `9.2293`. All `20 × 63 = 1,260` good–defect pairs were correctly ranked, giving **1.000 image-level AUROC**.

The separate localization check compared the highest-scoring 32 × 32 region of the resized image with the resized defect mask. It touched the annotation in **63 of 63** defect photos. One annotated pixel in the region counts as a hit, so this measures coarse localization. A deployed reject threshold would need representative validation data, and precise localization would need a pixel-level metric. [Method, numerical results, and screenshots](observation.md#results) · [Further metric references](docs/REFERENCES.md#3-mathematical--statistical-concepts)

## 9. ONNX export, Docker, and test coverage

- **ONNX export** serializes the ResNet feature extractor. This graph takes a normalized `1 × 3 × 256 × 256` tensor and returns `1 × 448 × 8 × 8` features. Image preprocessing and PaDiM scoring remain Python stages. Parity checks the maximum absolute feature difference on identical input against `1e-4`. [Exporter code](src/onnx_export.py) · [ONNX Runtime Python guide](https://onnxruntime.ai/docs/get-started/with-python.html)
- **Docker** builds an image containing the CPU runtime, code, dependencies, and weights. A container is an instance of that image. The default demo runs and exits. For the bottle run, a read-only mount supplies photos and writable mounts carry models and results back to the project folders. [Dockerfile](Dockerfile) · [Docker runbook](Manual.md#run-with-docker)
- **Testing** covers feature shapes and freezing, response to a synthetic defect, save/load consistency, AUROC arithmetic, distinct heatmap paths across defect types, and ONNX parity. The held-out bottle run is a separate end-to-end validation on real data. [Tests](tests/) · [Verification checks](observation.md#verification-checks)

## 10. Trace one real prediction

Open `test/broken_small/000.png` from the bottle dataset. Its image score was **10.0059**, with a peak cell at zero-based **row 4, column 2**. On the 256 × 256 image, the cell covers rows **128–159** and columns **64–95**.

1. Follow `cmd_score` to see how the fitted model and photo are loaded.
2. Follow `TorchBackboneExtractor.extract` to inspect the 8 × 8 feature grid.
3. Follow `PaDiM.score_features` to see how the position-specific distributions become a smoothed anomaly map.
4. Follow `PaDiM.score_image` and the CLI's peak-location calculation to connect the maximum to the JSON result and the chip highlighted in the overlay.

[Score entry point](src/cli.py) · [Extractor](src/extractors.py) · [Map and score implementation](src/padim.py) · [Photo, overlay, and mask](observation.md#localization-screenshots)

## 11. How to build and explain the project

To build up your understanding, run the synthetic demo first. Inspect one score map and check that the reported image score equals its maximum. Next, fit and reload a model on the real bottle training set. Compare a good and a defective test photo, then inspect the scores and overlays together. Finally, run the same workflow in Docker and explain what the separate ONNX check establishes. [Commands to try](Manual.md) · [Extended exercises](docs/LEARNING_GUIDE.md#11-exercises-in-rough-learning-order)

| Question someone may ask | A concise answer |
|---|---|
| What did you actually train? | I fitted a normal feature distribution at each of 64 grid positions. The ImageNet ResNet weights stayed frozen. |
| Why keep patch positions? | A bottle rim and its center have different normal appearances, so each position gets its own reference distribution. |
| What is the most important result? | The model ranked all 63 defective bottle test images above all 20 good ones. The reported AUROC and counts apply to the held-out bottle split. |
| Why keep the image score and the heatmap? | The score is useful for ranking images, and the heatmap shows the region that contributed to a high score. |
| Is the score a probability? | It is a distance-based anomaly score. An operational reject rule needs a threshold calibrated with separate validation data. |
| What does ONNX parity establish? | The CPU ONNX runtime and PyTorch return closely matching extractor features for the checked inputs. Matching an end-to-end score also requires the same preprocessing and PaDiM statistics. |

For a short presentation, show the input photo and heatmap first, draw the normal-only fit and scoring paths, then report AUROC with the test counts. Finish by explaining how you would choose a threshold and validate it for a different production line.

## 12. References in reading order

1. **MVTec AD**. Learn why good images form the training split and how defect labels and pixel masks are supplied. [MVTec dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
2. **ResNet**. Read the paper's residual learning section to understand the skip connections in the backbone. Follow with the model page to connect the architecture to pretrained weights. [ResNet paper](https://arxiv.org/abs/1512.03385) · [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
3. **PaDiM**. Read the method section on patch embeddings, Gaussian fitting, and Mahalanobis distance. Compare the paper's feature alignment with the 8 × 8 pooled grid used here. [PaDiM paper](https://arxiv.org/abs/2011.08785) · [Detailed project walkthrough](docs/LEARNING_GUIDE.md)
4. **Implementation libraries**. Use the function-level glossary alongside the source to look up NumPy operations, Pillow image methods, PyTorch tensors, and Python's CLI modules. [Library and language references](docs/REFERENCES.md#5-library--language-references-function-level)
5. **Reproducible runs and export**. Read how a Docker image becomes a container, then look at how ONNX Runtime loads and runs a graph. [Docker container guide](https://docs.docker.com/learn/content/what-is-a-container/) · [ONNX Runtime Python guide](https://onnxruntime.ai/docs/get-started/with-python.html)
6. **This project's evidence**. Reproduce the run, inspect the source photos and masks, and compare your per-image scores with the published run inventory. [Manual](Manual.md) · [Observation report](observation.md) · [Full image records](docs/observations/bottle-image-records.csv)
