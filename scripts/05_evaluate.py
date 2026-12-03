"""Final evaluation on the held-out test set. Run once, after all settings are frozen.

    python scripts/05_evaluate.py A B C

Writes reports/results.md (Dice per bone and mean, per model) and
reports/predictions_<model>.png (image / reference / prediction examples).
"""
import _path  # noqa: F401
import argparse

import cv2
import numpy as np
import torch

from src.common import REPORTS, RUNS
from src.dataset import list_pairs, load_image, to_tensor
from src.metrics import dice_per_class
from src.unet import UNet

COLORS = {1: (0, 200, 255), 2: (255, 120, 0)}


def colorize(img, mask):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for c, col in COLORS.items():
        out[mask == c] = (0.6 * out[mask == c] + 0.4 * np.array(col)).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = list_pairs(["test"])
    if not pairs:
        raise SystemExit("no test masks found")
    REPORTS.mkdir(exist_ok=True)
    lines = [f"# Test results ({len(pairs)} ROIs)", "",
             "| Model | Upper bone Dice | Lower bone Dice | Mean foreground Dice | Worst ROI |",
             "| --- | --- | --- | --- | --- |"]
    for name in args.names:
        model = UNet().to(device)
        model.load_state_dict(torch.load(RUNS / name / "best.pt", map_location=device))
        model.eval()
        upper, lower, means, panels = [], [], [], []
        for img_path, mask_path in pairs:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            ref = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            with torch.no_grad():
                pred = model(to_tensor(load_image(img_path)).unsqueeze(0).to(device)).argmax(1)[0]
            # score at the ROI's native resolution
            pred = cv2.resize(pred.cpu().numpy().astype(np.uint8), ref.shape[::-1],
                              interpolation=cv2.INTER_NEAREST)
            d = dice_per_class(pred, ref)
            vals = [v for v in d.values() if v is not None]
            if d[1] is not None:
                upper.append(d[1])
            if d[2] is not None:
                lower.append(d[2])
            means.append(float(np.mean(vals)))
            panels.append((means[-1], np.hstack([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR),
                                                 colorize(img, ref), colorize(img, pred)])))
        lines.append(f"| {name} | {np.mean(upper):.3f} | {np.mean(lower):.3f} | "
                     f"{np.mean(means):.3f} +/- {np.std(means):.3f} | {min(means):.3f} |")
        panels.sort(key=lambda p: p[0])
        show = panels[:4] + panels[-4:]  # four worst and four best
        cv2.imwrite(str(REPORTS / f"predictions_{name}.png"), np.vstack([p[1] for p in show]))
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
