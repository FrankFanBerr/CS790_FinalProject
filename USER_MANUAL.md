# User Manual

**Label-Efficient Finger Joint Bone Segmentation with U-Net**
MET CS 790 Computer Vision in AI, Fall 2026, Boston University. Project 1.
Group 7: Wenbo Fan (team leader) and The Anh Tran.

This manual explains how to set up the project and run the notebook
`CS790_Group7_FingerJoint_Segmentation.ipynb` from start to finish. Following sections 1 to 5
is enough to reproduce the test results and the test image figures.

## 1. What the project does

The notebook trains and evaluates a U-Net that outlines the two bones of a finger joint in a
180 x 180 X-ray crop. Every pixel gets one of three classes: 0 background (including the joint
gap), 1 upper bone, 2 lower bone. Three models are compared:

| Model | Trained on | Augmentation |
| --- | --- | --- |
| A | 59 seed images, labeled from scratch | No |
| B | 59 seed images, labeled from scratch | Yes |
| C | 59 seed images + 116 pool images outlined by model B and checked by hand | Yes |

## 2. What you need

- A computer with Windows, Linux or macOS. An NVIDIA GPU is recommended. Without one the
  notebook still runs, but training is slow.
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda.
- About 6 GB of free disk space (most of it for PyTorch).
- The two course data files from the Lecture 7 page on Blackboard: `Finger Joints.zip` and
  `hand.xlsx`. They are not in the GitHub repository and must not be uploaded anywhere.

Versions we used: Python 3.11.18, PyTorch 2.14.1+cu126 (Tran) and 2.11.0+cu128 (Fan),
NumPy 2.4.6, OpenCV 5.1.0.

## 3. Set up (once)

Open **Anaconda Prompt** (Windows) or a terminal (Linux, macOS).

**Step 1. Get the code.**

    git clone https://github.com/FrankFanBerr/CS790_FinalProject.git
    cd CS790_FinalProject

If you received the project as a folder or zip file, unzip it and `cd` into it.

**Step 2. Create the environment.**

    conda env create -f environment.yml
    conda activate cs790

**Step 3. Install PyTorch.** Pick the command for your machine from
<https://pytorch.org/get-started/locally/>. For a recent NVIDIA GPU on Windows or Linux:

    pip install torch --index-url https://download.pytorch.org/whl/cu126

Check that it works. The last value printed should be `True` if you have a usable GPU:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

**Step 4. Add the data.** Copy `Finger Joints.zip` and `hand.xlsx` into the `data` folder.
Do not unzip the zip file.

    CS790_FinalProject/
      data/
        Finger Joints.zip
        hand.xlsx

**Step 5. Extract the 250 images used in this project.**

    python scripts/01_make_split.py

This creates `data/rois/seed` (60 images), `data/rois/val` (30), `data/rois/test` (40) and
`data/rois/pool` (120), and `data/split.csv`. The selection is fixed by a random seed, so
everyone gets the same 250 images. The script prints a fingerprint that should read
`250 8637e03e`.

**Step 6 (optional). Run the self-tests.**

    python tests/test_core.py

Our hand-drawn labels are already in the `labels` folder, so you do not need to label anything.

## 4. Run the notebook

Make sure you are in the project folder with the environment active:

    cd CS790_FinalProject
    conda activate cs790

**Option 1: in the browser.**

    jupyter notebook

Click `CS790_Group7_FingerJoint_Segmentation.ipynb`, then choose **Run > Run All Cells**
(or **Cell > Run All** in older versions). When it finishes, save with Ctrl+S.

**Option 2: one command, no browser.** This runs every cell and saves the outputs into the
notebook file:

    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 CS790_Group7_FingerJoint_Segmentation.ipynb

### How long it takes

- If trained models already exist in `runs/A`, `runs/B` and `runs/C`, the notebook loads them
  and finishes in about a minute.
- If a model is missing, the notebook trains it first. On an RTX 4060, models A and B take
  about 5 minutes each. Model C trains on three times as many images and takes longer.

### Settings

The settings are at the top of the first code cell.

| Setting | Default | Meaning |
| --- | --- | --- |
| `RETRAIN` | `False` | `False` loads `runs/<model>/best.pt` when it exists and trains only missing models. `True` trains A, B and C again and overwrites the saved models. |
| `EPOCHS` | 300 | Training epochs per model. |
| `BATCH` | 8 | Batch size. |
| `LR` | 0.001 | Starting learning rate (cosine decay to zero). |
| `SEED` | 0 | Random seed for training. |
| `IMG_SIZE` | 256 | Size the images are resized to for the network. |

To reproduce everything from scratch, set `RETRAIN = True` and run all cells.

## 5. What you should see

The notebook prints tables and shows figures as it runs. Every figure is also saved in
`reports/notebook_results/`:

| File | Content |
| --- | --- |
| `01_sample_images.png` | Sample joint images |
| `02_label_examples.png` | X-rays with our hand labels |
| `03_augmentation.png` | One image with four augmented versions |
| `04_validation_curves.png` | Validation Dice during training for A, B and C |
| `05_pool_suggestions.png` | Model B predictions next to the checked pool labels |
| `06_test_predictions_model_A.png`, `_B.png`, `_C.png` | Test images: X-ray, hand label, prediction (four lowest and four highest scores per model) |
| `07_test_comparison_A_B_C.png` | The same six test images for all three models |
| `08_test_dice_per_image.png` | Dice of every test image, per model |
| `test_results.md` | The test results table |

Group sizes printed in section 2 of the notebook should be: seed 60 images and 59 masks,
val 30 and 30, test 40 and 40, pool 120 and 116. Five images have no mask because the joint
could not be identified.

Test results from our two machines (mean Dice over 40 test images, plus or minus the standard
deviation across images):

| Model | Tran (RTX 4060) | Fan (RTX 4070 Ti) |
| --- | --- | --- |
| A | 0.968 ± 0.013 | 0.967 ± 0.015 |
| B | 0.972 ± 0.013 | 0.974 ± 0.011 |
| C | 0.966 ± 0.011 | 0.968 ± 0.011 |

If you retrain, expect numbers close to these but not identical. Training on a GPU is not
exactly repeatable, and different PyTorch versions give slightly different results.

## 6. Troubleshooting

| Problem | What to do |
| --- | --- |
| `Could not find the project folder` | Start Jupyter from inside `CS790_FinalProject`, and keep the notebook in that folder. |
| `No images found in ...data/rois` | Do steps 4 and 5 of section 3. |
| `No module named 'torch'` | Do step 3 of section 3 with the `cs790` environment active. |
| `No module named 'cv2'` or `matplotlib` | The environment is not active. Run `conda activate cs790`. |
| The notebook says `CPU (no GPU found ...)` | PyTorch was installed without GPU support, or there is no NVIDIA GPU. The notebook still works. To use the GPU, reinstall PyTorch with the command for your CUDA version. |
| The kernel dies with `OMP: Error #15` | The first code cell sets `KMP_DUPLICATE_LIB_OK=TRUE` to prevent this. Make sure that cell ran first: use **Restart Kernel and Run All Cells**. |
| `CUDA out of memory` | Close other programs that use the GPU, or lower `BATCH` to 4. |
| Jupyter uses the wrong Python | Run `python -m ipykernel install --user --name cs790`, then pick the `cs790` kernel in the Kernel menu. |
| `jupyter` is not recognized | Run `conda activate cs790`. If it is still missing, run `pip install notebook`. |

## 7. Project files

| Path | Content |
| --- | --- |
| `CS790_Group7_FingerJoint_Segmentation.ipynb` | The notebook: the whole pipeline with results |
| `USER_MANUAL.md` | This manual |
| `README.md` | Short project overview |
| `LABELING.md` | The rules we followed when drawing labels |
| `environment.yml` | Conda environment |
| `labels/<group>/*.json` | Our Labelme outlines (no image pixels) |
| `labels/time_log.csv`, `labels/excluded.txt` | Labeling time and the excluded images |
| `scripts/01_make_split.py` | Extracts the 250 images from the zip file |
| `scripts/02` to `05` | The same steps as the notebook, as command-line scripts |
| `src/` | The code used by the scripts |
| `tests/test_core.py` | Self-tests |
| `data/` | Course data, extracted images and masks (not in git) |
| `runs/<model>/` | Trained weights `best.pt`, `log.csv`, `config.json` (not in git) |
| `reports/` | Results tables and figures |

## 8. Optional: repeat the labeling

You do not need this to run the notebook. To label images yourself, see `LABELING.md` and run:

    labelme data/rois/seed --output labels/seed --labels upper,lower --nodata --autosave

Draw one polygon named `upper` for the top bone and one named `lower` for the bottom bone,
then save. Repeat with `val` and `test`. To get model B's suggestions for the pool images
(existing label files are never overwritten):

    python scripts/04_suggest_labels.py --name B --subset pool
    labelme data/rois/pool --output labels/pool --labels upper,lower --nodata --autosave

Then run the notebook again. It rebuilds the masks from the label files every time.
