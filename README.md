# CS790 Project 1: Label-Efficient Finger Joint Bone Segmentation

Group 7: Wenbo Fan (team leader), The Anh Tran. MET CS 790 Computer Vision in AI, Fall 2026.

A three-class U-Net segments the two bones in each finger joint ROI (0 background,
1 upper bone, 2 lower bone). We compare three models to see how much augmentation and
model-assisted labeling help:

| Model | Training labels | Augmentation |
| --- | --- | --- |
| A | Seed set, drawn from scratch | No |
| B | Seed set, drawn from scratch | Yes |
| C | Seed set plus corrected model suggestions (pool) | Yes |

## Notebook and user manual

The whole pipeline, with results and test image figures, is in one notebook:
`CS790_Group7_FingerJoint_Segmentation.ipynb`. Step-by-step instructions for setting up
and running it are in `USER_MANUAL.md`.

## Data

The course dataset is not in this repository and must never be pushed. Put these two
files from the Lecture 7 page in `data/`:

- `Finger Joints.zip`: 41,060 grayscale 180 x 180 joint ROIs from 3,556 patients,
  named `<patient id>_<joint>.png` (dip2-5, pip2-5, mcp2-5).
- `hand.xlsx`: per-joint KL, osteophyte, JSN and erosion grades. The `id` column
  matches the patient id in the file names.

## Setup

    conda env create -f environment.yml
    conda activate cs790
    # then install PyTorch for your machine: https://pytorch.org/get-started/locally/
    python tests/test_core.py

## Workflow

Run everything from the repository root.

**1. Build the split** (same result for everyone, given the same seed):

    python scripts/01_make_split.py

This extracts 250 ROIs to `data/rois/`: test 40, val 30, seed 60, pool 120. Each
patient appears in only one subset, and ROIs are balanced over joint type and KL grade
so that severe joints are included.

**2. Label test, val and seed from scratch** in Labelme:

    labelme data/rois/seed --output labels/seed --labels upper,lower --nodata --autosave

Repeat with `test` and `val`. Rules are in `LABELING.md`. `--nodata` keeps image pixels
out of the JSON files, so `labels/` is safe to commit. Record your time in
`labels/time_log.csv`.

**3. Convert labels to masks and review the overlays:**

    python scripts/02_labels_to_masks.py

Fix anything it reports, and look through `reports/overlays/`.

**4. Train models A and B:**

    python scripts/03_train.py --name A --train seed
    python scripts/03_train.py --name B --train seed --augment

**5. Model-assisted labeling of the pool:**

    python scripts/04_suggest_labels.py --name B --subset pool
    labelme data/rois/pool --output labels/pool --labels upper,lower --nodata --autosave

Correct and save every suggestion (redraw it if it is too poor), log the time with
method `assisted`, then rerun step 3.

**6. Train model C:**

    python scripts/03_train.py --name C --train seed pool --augment

**7. Final test evaluation** (once, at the end):

    python scripts/05_evaluate.py A B C

Results go to `reports/results.md`, with example predictions in `reports/`.

## Layout

    src/        model, dataset, augmentation, metrics, polygon conversion
    scripts/    the numbered steps above
    labels/     Labelme JSON polygons (in git) and the time log
    data/       dataset, extracted ROIs, masks (not in git)
    runs/       checkpoints and training logs (not in git)
    reports/    results and figures
