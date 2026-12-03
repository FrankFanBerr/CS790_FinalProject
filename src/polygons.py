"""Conversion between Labelme polygon JSON files and integer masks."""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .common import CLASSES


def labelme_to_mask(json_path):
    """Rasterize a Labelme JSON. Returns (mask, problems). mask is None if unusable."""
    d = json.loads(Path(json_path).read_text(encoding="utf-8"))
    h, w = d["imageHeight"], d["imageWidth"]
    layers, problems = {}, []
    for shape in d.get("shapes", []):
        label = shape.get("label", "").strip().lower()
        if label not in ("upper", "lower"):
            problems.append(f"unknown label '{shape.get('label')}'")
            continue
        if shape.get("shape_type", "polygon") != "polygon" or len(shape["points"]) < 3:
            problems.append(f"'{label}' shape is not a polygon with 3+ points")
            continue
        layer = layers.setdefault(label, np.zeros((h, w), np.uint8))
        cv2.fillPoly(layer, [np.round(np.array(shape["points"])).astype(np.int32)], 1)
    for label in ("upper", "lower"):
        if label not in layers:
            problems.append(f"missing '{label}' polygon")
    if len(layers) < 2:
        return None, problems
    overlap = int(np.logical_and(layers["upper"], layers["lower"]).sum())
    # Where the two bones overlap in the X-ray projection (common in MCP joints), the
    # overlap is assigned to the lower bone. This is the convention in LABELING.md.
    mask = np.zeros((h, w), np.uint8)
    mask[layers["upper"] == 1] = CLASSES["upper"]
    mask[layers["lower"] == 1] = CLASSES["lower"]
    cy = {k: np.nonzero(v)[0].mean() for k, v in layers.items()}
    if cy["upper"] >= cy["lower"]:
        problems.append("'upper' polygon is below 'lower' (labels swapped?)")
    for label, layer in layers.items():
        if layer.mean() < 0.02:
            problems.append(f"'{label}' covers under 2% of the image")
    if (mask == CLASSES["upper"]).mean() < 0.02:
        problems.append("'upper' covers under 2% of the image after overlap handling")
    return mask, problems


def mask_to_labelme(mask, image_path, json_path, epsilon=1.0):
    """Write a Labelme JSON with one polygon per bone (largest connected region of each class)."""
    json_path = Path(json_path)
    shapes = []
    for label in ("upper", "lower"):
        layer = (mask == CLASSES[label]).astype(np.uint8)
        contours, _ = cv2.findContours(layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 20:
            continue
        pts = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2)
        if len(pts) < 3:
            continue
        shapes.append({"label": label, "points": pts.astype(float).tolist(), "group_id": None,
                       "description": "", "shape_type": "polygon", "flags": {}})
    doc = {"version": "5.2.1", "flags": {}, "shapes": shapes,
           "imagePath": os.path.relpath(image_path, json_path.parent).replace("\\", "/"),
           "imageData": None, "imageHeight": int(mask.shape[0]), "imageWidth": int(mask.shape[1])}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return len(shapes)
