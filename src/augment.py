"""Paired image/mask augmentation with OpenCV (training data only).

Vertical flips are deliberately absent: they would swap the upper and lower bone classes.
"""
import cv2
import numpy as np


def augment(image, mask, rng):
    """image: uint8 HxW, mask: uint8 HxW with values 0/1/2. Returns augmented copies."""
    h, w = image.shape
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.08, 0.08) * h
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += (tx, ty)
    image = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    if rng.random() < 0.5:  # left-right flip keeps upper/lower identity
        image, mask = image[:, ::-1], mask[:, ::-1]
    img = image.astype(np.float32) / 255.0
    img = np.clip((img - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
    img = img ** rng.uniform(0.8, 1.25)  # gamma
    return np.ascontiguousarray((img * 255).astype(np.uint8)), np.ascontiguousarray(mask)
