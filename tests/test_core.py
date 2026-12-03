"""Checks for the parts that do not need PyTorch. Run: python tests/test_core.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.augment import augment  # noqa: E402
from src.metrics import dice_per_class, mean_foreground_dice  # noqa: E402
from src.polygons import labelme_to_mask, mask_to_labelme  # noqa: E402


def fake_mask():
    m = np.zeros((180, 180), np.uint8)
    m[10:80, 50:130] = 1
    m[95:175, 45:135] = 2
    return m


def test_dice():
    m = fake_mask()
    assert dice_per_class(m, m) == {1: 1.0, 2: 1.0}
    assert dice_per_class(np.zeros_like(m), m) == {1: 0.0, 2: 0.0}
    swapped = np.where(m == 1, 2, np.where(m == 2, 1, 0))
    assert mean_foreground_dice(swapped, m) == 0.0
    half = m.copy(); half[10:45, 50:130] = 0          # upper prediction covers half the bone
    assert abs(dice_per_class(half, m)[1] - 2 / 3) < 1e-6
    only_upper = np.where(m == 1, 1, 0)
    assert dice_per_class(m, only_upper)[2] is None    # class absent from the reference


def test_polygon_round_trip():
    m = fake_mask()
    with tempfile.TemporaryDirectory() as d:
        jp = Path(d) / "labels" / "x.json"
        assert mask_to_labelme(m, Path(d) / "img" / "x.png", jp) == 2
        back, problems = labelme_to_mask(jp)
        assert not problems, problems
        assert mean_foreground_dice(back, m) > 0.98
        # swapped labels must be reported
        jp.write_text(jp.read_text().replace('"upper"', '"TMP"').replace('"lower"', '"upper"')
                      .replace('"TMP"', '"lower"'))
        _, problems = labelme_to_mask(jp)
        assert any("swapped" in p for p in problems)


def test_augment_keeps_classes_in_order():
    m = fake_mask()
    img = (m * 100).astype(np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a_img, a_mask = augment(img, m, rng)
        assert a_img.shape == img.shape and a_img.dtype == np.uint8
        assert set(np.unique(a_mask)) <= {0, 1, 2}
        assert np.nonzero(a_mask == 1)[0].mean() < np.nonzero(a_mask == 2)[0].mean()


def test_overlap_goes_to_lower():
    import json
    with tempfile.TemporaryDirectory() as d:
        jp = Path(d) / "x.json"
        sq = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        jp.write_text(json.dumps({"imageHeight": 180, "imageWidth": 180, "shapes": [
            {"label": "upper", "shape_type": "polygon", "points": sq(40, 10, 140, 100)},
            {"label": "lower", "shape_type": "polygon", "points": sq(50, 80, 130, 170)}]}))
        mask, problems = labelme_to_mask(jp)
        assert not problems, problems
        assert mask[90, 90] == 2 and mask[90, 45] == 1 and mask[50, 90] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
