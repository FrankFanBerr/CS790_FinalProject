"""Image/mask loading for training and inference."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment
from .common import IMG_SIZE, MASK_DIR, ROI_DIR


def list_pairs(subsets):
    """(image_path, mask_path) for every ROI in the given subsets that has a mask."""
    pairs = []
    for s in subsets:
        for mask_path in sorted((MASK_DIR / s).glob("*.png")):
            img_path = ROI_DIR / s / mask_path.name
            if img_path.exists():
                pairs.append((img_path, mask_path))
    return pairs


def load_image(path, size=IMG_SIZE):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def to_tensor(img):
    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


class RoiDataset(Dataset):
    def __init__(self, pairs, train=False, seed=0):
        self.pairs, self.train = pairs, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        img = load_image(img_path)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        if self.train:
            img, mask = augment(img, mask, self.rng)
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64))
