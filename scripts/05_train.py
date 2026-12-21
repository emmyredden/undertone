"""Goal 3: train a CNN to predict season from the photo alone.

    python scripts/05_train.py --out runs/exp1
    # quick CPU sanity run:
    python scripts/05_train.py --out runs/debug --limit 2000 --epochs 2 --arch mobilenet_v3_small --img-size 128
"""
import argparse
import json
import random
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from undertone.config import SEASONS
from undertone.data import FaceSeasonDataset, make_splits
from undertone.model import SeasonNet, build_transforms, pick_device


def run_epoch(model, loader, device, opt=None, ce=None, reg_weight=0.5, scaler=None):
    train = opt is not None
    model.train(train)
    tot, n, ys, ps = 0.0, 0, [], []
    mse = nn.MSELoss()
    for x, y, r in loader:
        x, y, r = x.to(device), y.to(device), r.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=scaler is not None):
            logits, reg = model(x)
            loss = ce(logits, y) + reg_weight * mse(reg.float(), r)
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        tot += loss.item() * len(y)
        n += len(y)
        ys.append(y.cpu())
        ps.append(logits.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return tot / n, (y == p).mean(), f1_score(y, p, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--meta", default="data/label_meta.json")
    ap.add_argument("--splits", default="data/splits.csv", help="created on first run, then reused")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v3_small", "efficientnet_b0"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--reg-weight", type=float, default=0.5, help="weight of the L*/hue regression loss")
    ap.add_argument("--keep-ambiguous", action="store_true",
                    help="train on near-boundary faces too (dropped from TRAIN by default)")
    ap.add_argument("--light-aug", action="store_true",
                    help="randomly re-light whole photos during training (lighting robustness)")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(a.meta).read_text())

    df = pd.read_csv(a.labels)
    sp = Path(a.splits)
    if sp.exists() and len(pd.read_csv(sp)) < 0.95 * len(df):
        print(f"{sp} only covers part of the labels (old quick run?); rebuilding it.")
        sp.unlink()
    if sp.exists():
        splits = pd.read_csv(sp)
        df = df.merge(splits, on="path")
        print(f"Using existing splits from {sp}")
    else:
        df = df.reset_index(drop=True)
        df["split"] = make_splits(df, seed=a.seed)
        sp.parent.mkdir(parents=True, exist_ok=True)
        df[["path", "split"]].to_csv(sp, index=False)
        print(f"Created splits -> {sp}")
    if a.limit:  # subsample AFTER splitting, so a quick run never shrinks the saved splits
        df = df.groupby("split", group_keys=False).sample(frac=min(1.0, a.limit / len(df)), random_state=a.seed)

    tr = df[df["split"] == "train"]
    if not a.keep_ambiguous:
        tr = tr[~tr["ambiguous"].astype(bool)]
    va = df[df["split"] == "val"]
    print(f"train {len(tr)} | val {len(va)} | test {(df['split'] == 'test').sum()}")

    norm = {"L_mean": float(tr["L"].mean()), "L_std": float(tr["L"].std()),
            "hue_mean": float(tr["hue"].mean()), "hue_std": float(tr["hue"].std())}
    device = pick_device(a.device)
    print(f"Device: {device}")

    dl_kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=device.type == "cuda",
                 persistent_workers=a.workers > 0)
    train_dl = DataLoader(FaceSeasonDataset(tr, SEASONS, build_transforms(a.img_size, True, a.light_aug), norm),
                          shuffle=True, drop_last=len(tr) > a.batch, **dl_kw)
    val_dl = DataLoader(FaceSeasonDataset(va, SEASONS, build_transforms(a.img_size, False), norm),
                        shuffle=False, **dl_kw)

    counts = tr["season"].value_counts().reindex(SEASONS).fillna(0).to_numpy()
    w = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(SEASONS), dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.05)

    model = SeasonNet(a.arch, pretrained=not a.no_pretrained, n_classes=len(SEASONS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        t = time.time()
        tl, ta, tf = run_epoch(model, train_dl, device, opt, ce, a.reg_weight, scaler)
        vl, vacc, vf = run_epoch(model, val_dl, device, None, ce, a.reg_weight)
        sched.step()
        hist.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": vacc, "val_f1": vf})
        print(f"ep {ep:2d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f} "
              f"macroF1 {vf:.3f} | {time.time() - t:.0f}s")
        if vf > best:
            best, bad = vf, 0
            torch.save({"state_dict": model.state_dict(), "arch": a.arch, "img_size": a.img_size,
                        "classes": SEASONS, "norm": norm, "L_thresh": meta["L_thresh"],
                        "hue_thresh": meta["hue_thresh"], "white_balance": meta.get("white_balance", False),
                        "val_f1": vf, "epoch": ep}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("Early stopping.")
                break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    print(f"Best val macro-F1 {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
