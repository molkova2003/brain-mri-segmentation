"""Data audit (Section B): class balance, lesion sizes, per-patient heterogeneity, channel statistics,
low-information slices, leakage check.   python audit.py --data-root ... --cache-dir ... --out audit"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mri_seg.data import CHANNEL_NAMES, check_patient_disjoint, fit_channel_stats, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/mri_dataset/dataset")
    ap.add_argument("--cache-dir", default="/content/mri_cache")
    ap.add_argument("--out", default="audit")
    ap.add_argument("--low-cov", type=float, default=0.10, help="brain-coverage fraction below which a slice is flagged low-information")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = {s: load_split(a.data_root, s, a.cache_dir) for s in ("train", "val", "test")}
    check_patient_disjoint({s: D[s][2] for s in D})
    summary = {"patient_disjoint": True}

    rows, slices = [], []
    for s, (im, mk, df) in D.items():
        area = mk.reshape(len(mk), -1).sum(1)
        cov = (im.max(axis=1) > 0).reshape(len(im), -1).mean(1)           # fraction of pixels where any channel > 0
        t = df[["image_path", "patient_id"]].copy()
        t["split"], t["area"], t["positive"], t["coverage"] = s, area, area > 0, cov
        for c in range(3):
            t[f"mean_ch{c}"] = im[:, c].reshape(len(im), -1).mean(1)
        slices.append(t)
        pa = area[area > 0]
        rows.append({"split": s, "patients": df.patient_id.nunique(), "slices": len(df), "positive": int((area > 0).sum()),
                     "empty": int((area == 0).sum()), "frac_empty": float((area == 0).mean()),
                     "area_min": int(pa.min()), "area_q25": float(np.percentile(pa, 25)), "area_median": float(np.median(pa)),
                     "area_q75": float(np.percentile(pa, 75)), "area_max": int(pa.max()),
                     "frac_pos_pixels_overall": float(mk.mean()), "mask_values": sorted(np.unique(mk).tolist())})
    split_tbl = pd.DataFrame(rows)
    split_tbl.to_csv(out / "split_summary.csv", index=False)
    S = pd.concat(slices, ignore_index=True)
    S.to_csv(out / "slice_table.csv", index=False)

    # per-patient heterogeneity
    P = S.groupby(["split", "patient_id"]).agg(n_slices=("area", "size"), n_pos=("positive", "sum")).reset_index()
    P["frac_pos"] = P.n_pos / P.n_slices
    P.to_csv(out / "per_patient.csv", index=False)
    summary["patients_with_no_positive_slice"] = int((P.n_pos == 0).sum())
    summary["slices_per_patient"] = P.n_slices.describe().to_dict()
    summary["frac_pos_per_patient"] = P.frac_pos.describe().to_dict()

    # channels (statistics fitted on train only)
    mean, std = fit_channel_stats(D["train"][0])
    summary["train_channel_mean"], summary["train_channel_std"] = dict(zip(CHANNEL_NAMES, mean)), dict(zip(CHANNEL_NAMES, std))
    tr = S[S.split == "train"]
    summary["train_mean_intensity_pos_vs_empty"] = {n: {"positive": float(tr[tr.positive][f"mean_ch{c}"].mean()),
                                                         "empty": float(tr[~tr.positive][f"mean_ch{c}"].mean())}
                                                     for c, n in enumerate(CHANNEL_NAMES)}
    # low-information / cut-off slices
    summary["coverage_quantiles"] = S.coverage.quantile([0, .01, .05, .25, .5, .75, 1]).to_dict()
    low = S[S.coverage < a.low_cov]
    summary["low_coverage"] = {"threshold": a.low_cov, "n": int(len(low)), "n_positive": int(low.positive.sum()),
                               "frac_of_all_empty_slices": float(len(low[~low.positive]) / max(1, (~S.positive).sum()))}
    low.sort_values("coverage").to_csv(out / "low_coverage_slices.csv", index=False)
    json.dump({"splits": split_tbl.to_dict("records"), **summary}, open(out / "audit_summary.json", "w"), indent=2, default=str)

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for s in ("train", "val", "test"):
        v = S[(S.split == s) & S.positive].area
        ax[0].hist(np.log10(v), bins=30, alpha=0.5, label=s, density=True)
    ax[0].set_xlabel("log10 lesion area (pixels), positive slices"); ax[0].legend()
    Pt = P[P.split == "train"]
    for s, c in zip(("train", "val", "test"), ("C0", "C1", "C2")):
        q = P[P.split == s]
        ax[1].scatter(q.n_slices, q.frac_pos, s=14, alpha=0.7, color=c, label=s)
    ax[1].set_xlabel("slices per patient"); ax[1].set_ylabel("fraction positive"); ax[1].legend()
    ax[2].hist(S.coverage, bins=40); ax[2].axvline(a.low_cov, color="r", ls="--")
    ax[2].set_xlabel("brain coverage (fraction of non-zero pixels)")
    fig.tight_layout(); fig.savefig(out / "audit_distributions.png", dpi=150); plt.close(fig)

    im, mk, df = D["train"]
    rng = np.random.default_rng(0)
    pos_i = rng.choice(np.where(mk.reshape(len(mk), -1).sum(1) > 0)[0], 4, replace=False)
    emp_i = rng.choice(np.where(mk.reshape(len(mk), -1).sum(1) == 0)[0], 4, replace=False)
    low_i = tr.sort_values("coverage").index[:4].to_numpy()
    fig, axes = plt.subplots(3, 12, figsize=(24, 6.5))
    for r, (idx, nm) in enumerate([(pos_i, "positive"), (emp_i, "empty"), (low_i, "lowest coverage")]):
        for j, i in enumerate(idx):
            for c in range(3):
                axes[r, j * 3 + c].imshow(im[i, c], cmap="bone"); axes[r, j * 3 + c].axis("off")
                axes[r, j * 3 + c].set_title(f"{nm} | {CHANNEL_NAMES[c]}" if c == 0 else CHANNEL_NAMES[c], fontsize=7)
            if mk[i].any():
                axes[r, j * 3 + 1].contour(mk[i], levels=[0.5], colors="r", linewidths=0.7)
    fig.tight_layout(); fig.savefig(out / "audit_examples.png", dpi=110); plt.close(fig)
    print(split_tbl.to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("patients_with_no_positive_slice", "low_coverage", "coverage_quantiles")}, indent=2, default=str))


if __name__ == "__main__":
    main()
