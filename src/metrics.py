"""Dice coefficient on integer masks (NumPy only, so it runs without PyTorch)."""
import numpy as np


def dice_per_class(pred, ref, classes=(1, 2)):
    """Dice = 2TP / (2TP + FP + FN) for each foreground class.

    Returns {class: dice}. A class missing from the reference is returned as None
    (excluded from averages). An empty prediction against a present reference scores 0.
    """
    out = {}
    for c in classes:
        p, r = pred == c, ref == c
        if r.sum() == 0:
            out[c] = None
            continue
        out[c] = float(2.0 * np.logical_and(p, r).sum() / (p.sum() + r.sum()))
    return out


def mean_foreground_dice(pred, ref, classes=(1, 2)):
    vals = [v for v in dice_per_class(pred, ref, classes).values() if v is not None]
    return float(np.mean(vals)) if vals else None
