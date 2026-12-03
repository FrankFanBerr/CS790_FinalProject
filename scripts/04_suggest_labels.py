"""Model-assisted labeling: predict masks for unlabeled ROIs and save them as Labelme polygons.

    python scripts/04_suggest_labels.py --name B --subset pool

Writes labels/<subset>/<roi>.json for ROIs that have no label yet (existing labels are
never overwritten). Open them in Labelme, correct every polygon, and save.
Refuses to run on val or test: those must be labeled from scratch.
"""
import _path  # noqa: F401
import argparse

import cv2
import torch

from src.common import LABEL_DIR, ROI_DIR, RUNS
from src.dataset import load_image, to_tensor
from src.polygons import mask_to_labelme
from src.unet import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run whose best.pt makes the suggestions")
    ap.add_argument("--subset", default="pool")
    args = ap.parse_args()
    if args.subset in ("val", "test"):
        raise SystemExit("val and test masks must be drawn from scratch, not from model suggestions")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(RUNS / args.name / "best.pt", map_location=device))
    model.eval()
    n = 0
    for img_path in sorted((ROI_DIR / args.subset).glob("*.png")):
        json_path = LABEL_DIR / args.subset / (img_path.stem + ".json")
        if json_path.exists():
            continue
        h, w = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).shape
        with torch.no_grad():
            pred = model(to_tensor(load_image(img_path)).unsqueeze(0).to(device)).argmax(1)[0]
        mask = cv2.resize(pred.cpu().numpy().astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_to_labelme(mask, img_path, json_path)
        n += 1
    print(f"wrote {n} suggested label files to {LABEL_DIR / args.subset}")


if __name__ == "__main__":
    main()
