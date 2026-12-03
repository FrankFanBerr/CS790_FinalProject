"""Shared paths and constants for the CS790 finger joint bone segmentation project."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZIP_PATH = DATA / "Finger Joints.zip"
XLSX_PATH = DATA / "hand.xlsx"
ROI_DIR = DATA / "rois"        # data/rois/<subset>/<patient>_<joint>.png  (not in git)
LABEL_DIR = ROOT / "labels"    # labels/<subset>/<patient>_<joint>.json    (Labelme, in git)
MASK_DIR = DATA / "masks"      # data/masks/<subset>/<patient>_<joint>.png (not in git)
SPLIT_CSV = DATA / "split.csv"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"

SUBSETS = ("test", "val", "seed", "pool")
# Mask values. "upper" is the bone at the top of the ROI, "lower" the one at the bottom.
CLASSES = {"background": 0, "upper": 1, "lower": 2}
IMG_SIZE = 256

ROI_NAME = re.compile(r"^(\d+)_((dip|pip|mcp)\d)\.png$")


def parse_roi_name(name):
    """'9000099_dip2.png' -> ('9000099', 'dip2', 'dip'); None if the name does not match."""
    m = ROI_NAME.match(Path(name).name)
    return (m.group(1), m.group(2), m.group(3)) if m else None
