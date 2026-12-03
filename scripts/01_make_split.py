"""Audit the dataset and build the patient-disjoint split.

Reads data/Finger Joints.zip and data/hand.xlsx, picks ROIs balanced over joint type
(DIP/PIP/MCP) and baseline KL grade (0, 1, 2, 3-4), uses each patient at most once
across all subsets, and extracts the chosen images to data/rois/<subset>/.
The result is deterministic for a given --seed, so both teammates get the same split.
"""
import _path  # noqa: F401
import argparse
import collections
import csv
import random
import zipfile

import openpyxl

from src.common import DATA, ROI_DIR, SPLIT_CSV, XLSX_PATH, ZIP_PATH, parse_roi_name


def load_kl():
    """{(patient_id, joint): baseline KL grade} from the 'hand' sheet."""
    ws = openpyxl.load_workbook(XLSX_PATH, read_only=True)["hand"]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    id_col = header.index("id")
    joint_cols = {}
    for j, name in enumerate(header):
        name = str(name)
        if name.startswith("v00") and name.endswith("_KL"):
            joint_cols[name[3:-3].lower()] = j
    kl = {}
    for r in rows:
        if r[id_col] is None:
            continue
        pid = str(int(r[id_col]))
        for joint, j in joint_cols.items():
            if r[j] is not None and (pid, joint) not in kl:
                kl[(pid, joint)] = int(r[j])
    return kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=790)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--val", type=int, default=30)
    ap.add_argument("--seed-set", type=int, default=60)
    ap.add_argument("--pool", type=int, default=120)
    args = ap.parse_args()

    z = zipfile.ZipFile(ZIP_PATH)
    members = sorted(n for n in z.namelist() if n.endswith(".png"))
    kl = load_kl()
    strata = collections.defaultdict(list)
    patients, no_label = set(), 0
    for name in members:
        parsed = parse_roi_name(name)
        if not parsed:
            continue
        pid, joint, group = parsed
        patients.add(pid)
        grade = kl.get((pid, joint))
        if grade is None:
            no_label += 1
            continue
        strata[(group, min(grade, 3))].append((pid, joint, grade, name))
    print(f"{len(members)} ROI images, {len(patients)} patients, {no_label} ROIs without a KL grade")
    for key in sorted(strata):
        print(f"  {key[0]} KL{'3-4' if key[1] == 3 else key[1]}: {len(strata[key])}")

    rng = random.Random(args.seed)
    for key in sorted(strata):
        rng.shuffle(strata[key])
    keys, used, rows = sorted(strata), set(), []
    sizes = [("test", args.test), ("val", args.val), ("seed", args.seed_set), ("pool", args.pool)]
    turn = 0
    for subset, n in sizes:
        got = 0
        while got < n:
            if not any(strata[k] for k in keys):
                raise SystemExit("ran out of ROIs")
            key = keys[turn % len(keys)]
            turn += 1
            while strata[key]:
                pid, joint, grade, name = strata[key].pop()
                if pid not in used:
                    used.add(pid)
                    rows.append((subset, pid, joint, grade, name))
                    got += 1
                    break

    for subset, pid, joint, grade, name in rows:
        out = ROI_DIR / subset / f"{pid}_{joint}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(z.read(name))
    DATA.mkdir(exist_ok=True)
    with open(SPLIT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "patient_id", "joint", "kl_v00", "file"])
        for subset, pid, joint, grade, name in rows:
            w.writerow([subset, pid, joint, grade, f"{pid}_{joint}.png"])
    assert len({r[1] for r in rows}) == len(rows), "a patient appears twice"
    print(f"wrote {SPLIT_CSV} and extracted {len(rows)} ROIs to {ROI_DIR}")
    for subset, _ in sizes:
        sub = [r for r in rows if r[0] == subset]
        by_group = collections.Counter(r[2][:3] for r in sub)
        by_kl = collections.Counter(r[3] for r in sub)
        print(f"  {subset}: {len(sub)} ROIs, joints {dict(sorted(by_group.items()))}, KL {dict(sorted(by_kl.items()))}")


if __name__ == "__main__":
    main()
