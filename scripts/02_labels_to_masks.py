"""Convert Labelme polygons in labels/<subset>/ to integer masks in data/masks/<subset>/.

Checks every file (both bones present, no overlap, upper above lower) and writes an
overlay preview to reports/overlays/<subset>/ so masks can be reviewed by eye.
"""
import _path  # noqa: F401
import argparse

import cv2
import numpy as np

from src.common import LABEL_DIR, MASK_DIR, REPORTS, ROI_DIR, SUBSETS
from src.polygons import labelme_to_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*", default=list(SUBSETS))
    args = ap.parse_args()
    n_ok = n_bad = 0
    for subset in args.subsets:
        todo = len(list((ROI_DIR / subset).glob("*.png")))
        files = sorted((LABEL_DIR / subset).glob("*.json"))
        written = set()
        for jp in files:
            mask, problems = labelme_to_mask(jp)
            if problems:
                print(f"[{subset}] {jp.name}: " + "; ".join(problems))
            if mask is None:
                n_bad += 1
                continue
            img = cv2.imread(str(ROI_DIR / subset / (jp.stem + ".png")), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != mask.shape:
                print(f"[{subset}] {jp.name}: image missing or size differs from label")
                n_bad += 1
                continue
            out = MASK_DIR / subset / (jp.stem + ".png")
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), mask)
            over = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            over[mask == 1] = (0.6 * over[mask == 1] + 0.4 * np.array([0, 200, 255])).astype(np.uint8)
            over[mask == 2] = (0.6 * over[mask == 2] + 0.4 * np.array([255, 120, 0])).astype(np.uint8)
            op = REPORTS / "overlays" / subset / (jp.stem + ".png")
            op.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(op), np.hstack([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), over]))
            written.add(jp.stem)
            n_ok += 1
        # Masks must mirror the current labels. A mask left over from an earlier version of a
        # label (for example a model suggestion that was later emptied to exclude the ROI)
        # would otherwise still be used for training.
        stale = 0
        for folder in (MASK_DIR / subset, REPORTS / "overlays" / subset):
            for old in folder.glob("*.png"):
                if old.stem not in written:
                    old.unlink()
                    stale += folder == MASK_DIR / subset
        print(f"{subset}: {len(files)} label files for {todo} ROIs, {len(written)} masks"
              + (f", removed {stale} stale masks" if stale else ""))
    print(f"masks written: {n_ok}, unusable labels: {n_bad}")


if __name__ == "__main__":
    main()
