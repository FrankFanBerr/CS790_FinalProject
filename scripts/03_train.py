"""Train the three-class U-Net.

Model A: python scripts/03_train.py --name A --train seed
Model B: python scripts/03_train.py --name B --train seed --augment
Model C: python scripts/03_train.py --name C --train seed pool --augment
"""
import _path  # noqa: F401
import argparse
import csv
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common import RUNS
from src.dataset import RoiDataset, list_pairs
from src.metrics import mean_foreground_dice
from src.unet import UNet, soft_dice_loss


def evaluate(model, loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            for p, r in zip(pred, y.numpy()):
                d = mean_foreground_dice(p, r)
                if d is not None:
                    scores.append(d)
    return float(np.mean(scores)) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", default=["seed"], help="subsets used for training")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many epochs without improvement; 0 trains the full budget")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if set(args.train) & {"val", "test"}:
        raise SystemExit("val and test must never be used for training")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_pairs, val_pairs = list_pairs(args.train), list_pairs(["val"])
    if not train_pairs or not val_pairs:
        raise SystemExit("no training or validation masks found; run scripts/02_labels_to_masks.py first")
    print(f"device {device}, {len(train_pairs)} training ROIs, {len(val_pairs)} validation ROIs")
    train_loader = DataLoader(RoiDataset(train_pairs, train=args.augment, seed=args.seed),
                              batch_size=args.batch, shuffle=True, drop_last=len(train_pairs) > args.batch)
    val_loader = DataLoader(RoiDataset(val_pairs), batch_size=args.batch)

    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Cosine decay to zero: the same schedule and epoch budget for every model, so A, B and C
    # are compared fairly and the validation curve settles instead of bouncing.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_train": len(train_pairs),
                                                 "n_val": len(val_pairs)}, indent=1))
    best, best_epoch = -1.0, 0
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_dice"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = F.cross_entropy(logits, y) + soft_dice_loss(logits, y)
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            sched.step()
            val = evaluate(model, val_loader, device)
            log.writerow([epoch, f"{np.mean(losses):.4f}", f"{val:.4f}"]); f.flush()
            print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val Dice {val:.4f}")
            if val > best:
                best, best_epoch = val, epoch
                torch.save(model.state_dict(), out / "best.pt")
            elif args.patience and epoch - best_epoch >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs")
                break
    print(f"best validation Dice {best:.4f} at epoch {best_epoch}; saved {out / 'best.pt'}")


if __name__ == "__main__":
    main()
