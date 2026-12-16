"""Prediction overlays on TEST slices for the frozen models (first seed of each).
   python make_overlays.py --root results_root --data-root ... --cache-dir ..."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mri_seg.data import load_all
from mri_seg.metrics import add_slice_metrics
from mri_seg.models import build_model
from mri_seg.train import predict_probs

ORDER = ["light", "mid", "standard"]


def overlay(ax, img, mask, color, title):
    ax.imshow(img, cmap="gray")
    m = np.ma.masked_where(~mask, np.ones_like(mask, float))
    ax.imshow(m, cmap=matplotlib.colors.ListedColormap([color]), alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_root")
    ap.add_argument("--data-root", default="/content/mri_dataset/dataset")
    ap.add_argument("--cache-dir", default="/content/mri_cache")
    ap.add_argument("--channel", type=int, default=1, help="channel shown (1 = FLAIR)")
    a = ap.parse_args()
    root = Path(a.root)
    frozen = json.load(open(root / "frozen.json"))["runs"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = load_all(a.data_root, a.cache_dir, device, splits=("train", "test"))
    test = data["test"]
    gt = test.masks.cpu().numpy().astype(bool)
    imgs = test.images.cpu().numpy()

    preds, dice = {}, {}
    for m in ORDER:
        cand = sorted((v["seed"], n, v) for n, v in frozen.items() if v["model"] == m)
        if not cand:
            continue
        _, name, v = cand[0]
        model = build_model(m).to(device)
        model.load_state_dict(torch.load(root / "runs" / name / "best.pt", map_location=device))
        p = (predict_probs(model, test, device).float() > v["threshold"]).cpu().numpy()
        preds[m] = p
        c = test.df[["image_path", "patient_id"]].copy()
        c["tp"] = (p & gt).sum((1, 2)); c["fp"] = (p & ~gt).sum((1, 2)); c["fn"] = (~p & gt).sum((1, 2))
        dice[m] = add_slice_metrics(c).dice.to_numpy()
    models = list(preds)
    ref = "standard" if "standard" in models else models[-1]
    area = gt.sum((1, 2))
    pos = np.where(area > 0)[0]
    order = pos[np.argsort(dice[ref][pos])]
    cases = [("worst (ref model)", order[0]), ("median (ref model)", order[len(order) // 2]), ("best (ref model)", order[-1])]
    small = pos[np.argsort(area[pos])][:max(1, len(pos) // 20)]
    cases.append(("small lesion (bottom 5% area)", small[np.argmax(dice[ref][small])] if len(small) else order[0]))
    if "light" in preds and "standard" in preds:
        d = dice["light"][pos] - dice["standard"][pos]
        cases.append(("light >> standard", pos[np.argmax(d)]))
        cases.append(("standard >> light", pos[np.argmin(d)]))
    emp = np.where(area == 0)[0]
    fp = sum(preds[m][emp].sum((1, 2)) for m in models)
    if len(emp) and fp.max() > 0:
        cases.append(("empty slice, largest false positive", emp[np.argmax(fp)]))

    fig, axes = plt.subplots(len(cases), 2 + len(models), figsize=(2.3 * (2 + len(models)), 2.4 * len(cases)))
    for r, (label, i) in enumerate(cases):
        axes[r, 0].imshow(imgs[i, a.channel], cmap="gray"); axes[r, 0].axis("off")
        axes[r, 0].set_title(f"{label}\n{test.df.patient_id[i]}", fontsize=7)
        overlay(axes[r, 1], imgs[i, a.channel], gt[i], "red", f"ground truth ({area[i]} px)")
        for j, m in enumerate(models):
            overlay(axes[r, 2 + j], imgs[i, a.channel], preds[m][i], "cyan", f"{m}  Dice {dice[m][i]:.2f}")
    fig.tight_layout()
    out = root / "analysis" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "overlays.png", dpi=140)
    print("saved", out / "overlays.png")


if __name__ == "__main__":
    main()
