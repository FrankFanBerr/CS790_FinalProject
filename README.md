# CS790 Project 1: Label-Efficient Finger Joint Bone Segmentation

Group 7: Wenbo Fan (team leader), The Anh Tran. MET CS 790, Boston University, Fall 2026.

A three-class U-Net separates background (0), upper bone (1), and lower bone (2).

## Setup menu

- [Results from both authors](#results-from-both-authors)
- [Notebook and user manual](#notebook-and-user-manual)
- [1. Environment setup](#1-environment-setup)
- [2. Data preparation](#2-data-preparation)
- [3. Reproduce training](#3-reproduce-training)
- [4. Evaluation](#4-evaluation)
- [Optional annotation workflow](#optional-annotation-workflow)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)

## Results from both authors

| Model | Training labels | Augmentation |
| --- | --- | --- |
| A | 59 manual seed masks | No |
| B | Same 59 seed masks | Yes |
| C | 59 seed + 116 reviewed pool masks = 175 | Yes |

Native-resolution evaluation on the same 40 held-out test ROIs:

| Author | Model | Upper Dice | Lower Dice | Mean foreground Dice ± SD | Worst ROI |
| --- | --- | ---: | ---: | ---: | ---: |
| The Anh Tran | A | 0.963 | 0.972 | 0.968 ± 0.013 | 0.932 |
| The Anh Tran | B | 0.966 | 0.978 | **0.972 ± 0.013** | 0.934 |
| The Anh Tran | C | 0.960 | 0.972 | 0.966 ± 0.011 | 0.941 |
| Wenbo Fan | A | 0.962 | 0.972 | 0.967 ± 0.015 | 0.925 |
| Wenbo Fan | B | 0.968 | 0.979 | **0.974 ± 0.011** | 0.944 |
| Wenbo Fan | C (corrected) | 0.962 | 0.973 | 0.968 ± 0.011 | 0.945 |

Sources: [Tran](reports/results.md), [Fan](reports/results_wenbo.md), [provenance](reports/EVALUATION_NOTES.md). Bold marks the highest mean per author. SD describes variation across test ROIs, not confidence intervals or random seeds. Both executions use training seed 0 on different machines. B has the highest observed mean; statistical significance was not tested.

Both authors confirm 175 training images for their reported C models. Fan's superseded 179-mask result included four stale masks and is [archived](reports/archive/results_wenbo_before_mask_cleanup.md), not an independent third run. Historical provenance notes predate confirmation of Tran's count. Fan's corrective reanalysis followed inspection of earlier test results.

Annotation records estimate 66.1 seconds per seed ROI versus 32.0 seconds per reviewed pool ROI. These are uncontrolled session estimates from one annotator, not a proven causal speedup.

## Notebook and user manual

The whole pipeline, with results and test image figures, is in one notebook:
`CS790_Group7_FingerJoint_Segmentation.ipynb`. Step-by-step instructions for setting up
and running it are in [`USER_MANUAL.md`](USER_MANUAL.md).

## 1. Environment setup

Install Git and Conda (Anaconda or Miniconda). Open Anaconda Prompt or a Conda-enabled terminal:

```sh
git clone https://github.com/FrankFanBerr/CS790_FinalProject.git
cd CS790_FinalProject
conda env create -f environment.yml
conda activate cs790
```

The environment provides Python 3.11, NumPy, OpenCV, openpyxl, Matplotlib, Jupyter, and Labelme. Install PyTorch separately inside this environment using the [official installation selector](https://pytorch.org/get-started/locally/). Select your OS, Pip, Python, and the CPU/CUDA build appropriate for your machine.

Verify dependencies and run the core checks:

```sh
python -c "import torch, cv2, numpy, openpyxl; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python tests/test_core.py
```

The test script prints `ok` for each successful check. Training automatically uses CUDA if available, otherwise CPU; the scripts do not select Apple MPS. A GPU is useful for training. No historical environment lockfile was recorded, so exact scores may vary across machines and library versions.

## 2. Data preparation

Obtain the authorized course files from Lecture 7 and place them at these exact paths:

```text
data/Finger Joints.zip
data/hand.xlsx
```

Keep the ZIP intact. It contains 41,060 grayscale 180 x 180 joint crops from 3,556 patient identifiers. The spreadsheet supplies joint-level grades. The dataset is not included in GitHub. Never push raw images, extracted crops, masks, overlays, prediction panels, or checkpoints; `.gitignore` excludes these outputs.

Run all commands from the repository root with `cs790` active:

```sh
python scripts/01_make_split.py --seed 790
python scripts/02_labels_to_masks.py
```

For reproduction, use the committed Labelme annotations; redrawing labels or regenerating suggestions is unnecessary. The split script produces `data/split.csv` and `data/rois/<subset>/`, sampling across joint-family and KL-grade strata with each patient identifier selected at most once.

| Subset | Selected ROIs | Usable masks | Purpose |
| --- | ---: | ---: | --- |
| seed | 60 | 59 | Train A/B and part of C |
| pool | 120 | 116 | Additional C labels |
| val | 30 | 30 | Checkpoint selection |
| test | 40 | 40 | Held-out evaluation |
| Total | 250 | 245 | Patient-disjoint selection |

Conversion creates `data/masks/` and `reports/overlays/`. Review warnings and overlays using [LABELING.md](LABELING.md). The exclusion list alone does not filter training: training uses available image/mask pairs. Conversion removes stale masks when labels are unusable. Verify counts before training:

```sh
python -c "from src.dataset import list_pairs; print({s: len(list_pairs([s])) for s in ['seed','pool','val','test']})"
```

Expected counts: seed 59, pool 116, val 30, test 40. Investigate mismatches before continuing. Use a fresh checkout/data directory for different split experiments: extraction does not clean up old split images.

## 3. Reproduce training

Explicit commands for the reported settings:

```sh
python scripts/03_train.py --name A --train seed --epochs 300 --patience 0 --batch 8 --lr 0.001 --seed 0
python scripts/03_train.py --name B --train seed --augment --epochs 300 --patience 0 --batch 8 --lr 0.001 --seed 0
python scripts/03_train.py --name C --train seed pool --augment --epochs 300 --patience 0 --batch 8 --lr 0.001 --seed 0
```

Models use 256 x 256 inputs, cross-entropy plus foreground soft Dice loss, Adam, and cosine learning-rate decay. `--patience 0` disables early stopping; the highest validation-Dice checkpoint is retained. Validation/test subsets are rejected as training inputs.

| Output | Contents |
| --- | --- |
| `runs/<name>/config.json` | Arguments and actual train/validation counts |
| `runs/<name>/log.csv` | Epoch, training loss, validation Dice |
| `runs/<name>/best.pt` | Best validation checkpoint |

Expected `n_train`: A=59, B=59, C=175; `n_val`=30. Reusing a name overwrites its configuration/log and can replace its checkpoint. Use names such as `A_trial2` for new experiments, and pass those names to evaluation. There is no resume option.

With incomplete batches dropped, A/B receive 7 updates per epoch and C receives 21. Equal epochs therefore do not mean equal optimizer-update budgets.

## 4. Evaluation

After choosing settings using validation data and obtaining all three checkpoints:

```sh
python scripts/05_evaluate.py A B C
```

Outputs:

- `reports/results.md`: per-class Dice, mean foreground Dice, across-ROI SD, and minimum ROI score.
- `reports/predictions_<name>.png`: four lowest- and four highest-scoring examples, with input/reference/prediction columns. Keep these private local outputs.

**Evaluation overwrites `reports/results.md`**, including when custom run names are used. Preserve the committed Tran report before evaluating in an existing checkout, and save each new report under a distinct name afterward. The evaluator restores predictions to native reference dimensions; classes absent from the reference are omitted from scoring.

Retain configurations, logs, checkpoints, split manifest, and environment versions for each experiment. Do not tune settings on the test set; identify corrective reanalyses explicitly.

## Optional annotation workflow

This explains how labels were created. Use a separate working copy for new annotation experiments so committed labels remain available for reproduction.

Draw seed/validation/test labels from scratch:

```sh
labelme data/rois/seed --output labels/seed --labels upper,lower --nodata --autosave
labelme data/rois/val --output labels/val --labels upper,lower --nodata --autosave
labelme data/rois/test --output labels/test --labels upper,lower --nodata --autosave
```

Follow [LABELING.md](LABELING.md), convert masks, and train B before creating suggestions:

```sh
python scripts/04_suggest_labels.py --name B --subset pool
labelme data/rois/pool --output labels/pool --labels upper,lower --nodata --autosave
python scripts/02_labels_to_masks.py pool
```

Existing JSON files are skipped, so the committed pool labels normally cause zero new suggestions. The script refuses suggestions for validation/test. Review every contour, record exclusions, and regenerate masks before C training. `--nodata` keeps image pixels out of JSON files.

The recorded pool review accepted 76 suggestions unchanged, corrected 40, and excluded 4. Although the written protocol recommends teammate review, the actual experiment used one annotator without an independent agreement measurement. Record consistent active timing for new studies; the existing `labels/time_log.csv` contains session estimates.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `conda` / `labelme` unavailable | Use Anaconda Prompt and activate `cs790`. |
| Missing `torch` | Install PyTorch in the active environment using the official selector. |
| CUDA unavailable | Check the PyTorch build and GPU driver; CPU fallback is automatic. |
| Missing ZIP/XLSX | Check exact names and placement in `data/`. |
| No training/validation masks | Extract the split, convert labels, and inspect missing image/mask pairs. |
| C reports 179 | Check the four excluded pool annotations and rerun conversion to remove stale masks. |
| Missing `best.pt` | Finish training the named model; evaluation names must match run folders. |
| GPU out of memory | Reduce `--batch` and document the change; this differs from the reported batch-8 setup. |
| Zero new suggestions | Existing JSON labels are intentionally preserved. |
| Slight score differences | Compare configurations/manifests and account for hardware/library nondeterminism. |

## Repository layout

```text
environment.yml   Conda dependencies; install PyTorch separately
LABELING.md        Polygon rules and annotation protocol
src/               Model, datasets, augmentation, metrics, polygons
scripts/           Split, masks, training, suggestions, evaluation
tests/             Core implementation checks
labels/            JSON polygons, exclusions, time log
data/              Private dataset, split, ROIs, masks (local only)
runs/              Configurations, logs, checkpoints (local only)
reports/           Result summaries/provenance; local image outputs
```
