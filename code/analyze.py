"""Aggregate frozen test results: tables, patient-level paired bootstrap, lesion-size subgroups,
failure cases and figures.   python analyze.py --root results_root"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mri_seg.metrics import add_slice_metrics, paired_patient_bootstrap, per_patient_table, summarize

KEY = ["pos_dice_mean", "fg_dice_pooled", "fg_iou_pooled", "slice_dice_mean", "pos_iou_mean", "pos_miss_rate",
       "empty_fp_rate", "empty_fp_pixels_median", "patient_pos_dice_mean", "patient_pos_dice_std", "patient_pos_dice_min"]
ORDER = ["light", "mid", "standard"]


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else f"{x.mean():.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_root")
    ap.add_argument("--margin", type=float, default=0.02, help="non-inferiority margin on patient-level positive Dice (set & justify BEFORE looking at test)")
    ap.add_argument("--size-edges", default="1,100,500,1500", help="lesion-area bin edges in pixels (use the audit to choose)")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "analysis"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    frozen = json.load(open(root / "frozen.json"))["runs"]
    models = [m for m in ORDER if any(v["model"] == m for v in frozen.values())]

    # ---------- load ----------
    R, S, C = {}, {}, {}   # results.json, test summary, per-slice counts   keyed by (model, seed)
    for name, v in frozen.items():
        d = root / "runs" / name
        k = (v["model"], v["seed"])
        R[k] = json.load(open(d / "results.json"))
        S[k] = json.load(open(d / "test_metrics.json"))["summary"]
        C[k] = add_slice_metrics(pd.read_csv(d / "test_counts.csv"))
    base = json.load(open(root / "baseline_empty" / "metrics.json"))["test"]
    base_counts = add_slice_metrics(pd.read_csv(root / "baseline_empty" / "test_counts.csv"))

    # ---------- main results table (mean ± std over seeds) ----------
    rows = [{"model": "always-empty", **{k: f"{base[k]:.4f}" for k in KEY}, "params": 0, "gflops": 0, "train_min": 0,
             "ms/slice": 0, "epochs": 0}]
    for m in models:
        ks = [k for k in S if k[0] == m]
        r = {"model": f"{m} {R[ks[0]]['widths']}"}
        for c in KEY:
            r[c] = ms([S[k][c] for k in ks])
        r["params"] = R[ks[0]]["params"]
        r["gflops"] = round(R[ks[0]]["gflops_per_slice"], 2)
        r["train_min"] = ms([R[k]["train_time_s"] / 60 for k in ks])
        r["ms/slice"] = ms([R[k]["inference_ms_per_slice"] for k in ks])
        r["epochs"] = ms([R[k]["epochs_run"] for k in ks])
        rows.append(r)
    main_tbl = pd.DataFrame(rows)
    main_tbl.to_csv(out / "main_results.csv", index=False)
    try:
        md = main_tbl.to_markdown(index=False)
    except ImportError:   # tabulate missing
        md = main_tbl.to_string(index=False)
    (out / "main_results.md").write_text(md)
    # per-seed values (stability)
    seed_rows = [{"model": m, "seed": s, **{c: S[(m, s)][c] for c in KEY}} for (m, s) in sorted(S)]
    pd.DataFrame(seed_rows).to_csv(out / "per_seed_results.csv", index=False)

    # ---------- patient-level paired bootstrap (seed-averaged per-patient values) ----------
    pp = {}
    for m in models:
        tabs = [per_patient_table(C[k]) for k in C if k[0] == m]
        pp[m] = sum(t[["pos_dice", "pooled_dice", "pos_iou"]] for t in tabs) / len(tabs)
        pp[m].to_csv(out / f"per_patient_{m}.csv")
    comp_rows = []
    pairs = [(x, y) for x, y in [("light", "standard"), ("mid", "standard"), ("light", "mid")] if x in pp and y in pp]
    for x, y in pairs:
        for col in ("pos_dice", "pooled_dice"):
            r = paired_patient_bootstrap(pp[x], pp[y], col)
            r.update({"a": x, "b": y, "metric": col, "noninferior_vs_margin": bool(r["ci_low"] > -a.margin) if col == "pos_dice" else ""})
            comp_rows.append(r)
    comp = pd.DataFrame(comp_rows, columns=["a", "b", "metric", "n_patients", "mean_diff", "ci_low", "ci_high", "noninferior_vs_margin"])
    comp.to_csv(out / "paired_patient_bootstrap.csv", index=False)

    # ---------- lesion-size subgroup analysis (positive slices) ----------
    edges = [float(x) for x in a.size_edges.split(",")] + [np.inf]
    labels = [f"[{int(edges[i])},{'inf' if np.isinf(edges[i+1]) else int(edges[i+1])})" for i in range(len(edges) - 1)]
    size_rows = []
    for m in models:
        for s in sorted(k[1] for k in C if k[0] == m):
            c = C[(m, s)]
            c = c[c.gt_area > 0].copy()
            c["bin"] = pd.cut(c.gt_area, edges, labels=labels, right=False)
            for b, g in c.groupby("bin", observed=False):
                size_rows.append({"model": m, "seed": s, "bin": b, "n": len(g), "dice": g.dice.mean() if len(g) else np.nan,
                                  "detected": (g.tp > 0).mean() if len(g) else np.nan})
    size_df = pd.DataFrame(size_rows)
    size_df["bin"] = pd.Categorical(size_df["bin"], categories=labels, ordered=True)
    size_agg = size_df.groupby(["model", "bin"], observed=False).agg(n=("n", "first"), dice=("dice", "mean"),
                                                                    dice_sd=("dice", "std"), detected=("detected", "mean")).reset_index()
    size_agg.to_csv(out / "size_subgroups.csv", index=False)

    # ---------- failure cases ----------
    for m in models:
        cs = [C[k].set_index("image_path") for k in C if k[0] == m]
        d = cs[0][["patient_id", "gt_area"]].copy()
        d["dice_mean_over_seeds"] = sum(c.dice for c in cs) / len(cs)
        d["pred_area_mean"] = sum(c.pred_area for c in cs) / len(cs)
        d[d.gt_area > 0].sort_values("dice_mean_over_seeds").head(25).to_csv(out / f"worst_positive_{m}.csv")
        d[d.gt_area == 0].sort_values("pred_area_mean", ascending=False).head(25).to_csv(out / f"worst_empty_fp_{m}.csv")

    # ---------- figures ----------
    col = {"light": "#2a9d8f", "mid": "#e9c46a", "standard": "#e76f51"}
    # 1 training curves (first seed)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in models:
        k = sorted(k for k in R if k[0] == m)[0]
        h = pd.read_csv(root / "runs" / f"{m}_lr{R[k]['config']['lr']:g}_s{k[1]}" / "history.csv")
        ax[0].plot(h.epoch, h.train_loss, color=col[m], label=m)
        ax[1].plot(h.epoch, h.val_pos_dice, color=col[m], label=m)
    ax[0].set_title("training loss"); ax[1].set_title("validation positive-slice Dice (thr 0.5)")
    for x in ax: x.set_xlabel("epoch"); x.legend()
    fig.tight_layout(); fig.savefig(out / "figures/training_curves.png", dpi=150); plt.close(fig)
    # 2 capacity vs performance and cost
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for m in models:
        ks = [k for k in S if k[0] == m]
        y = [S[k]["pos_dice_mean"] for k in ks]
        for i, (xv, xl) in enumerate([(R[ks[0]]["params"] / 1e6, "parameters (M)"), (R[ks[0]]["gflops_per_slice"], "GFLOPs / slice"),
                                      (np.mean([R[k]["train_time_s"] for k in ks]) / 60, "training time (min)")]):
            ax[i].errorbar(xv, np.mean(y), yerr=np.std(y, ddof=1) if len(y) > 1 else 0, fmt="o", color=col[m], capsize=4, label=m)
            ax[i].scatter([xv] * len(y), y, color=col[m], alpha=0.35, s=14)
            ax[i].set_xlabel(xl); ax[i].set_ylabel("test positive-slice Dice")
    ax[0].set_xscale("log"); ax[1].set_xscale("log"); ax[0].legend()
    fig.tight_layout(); fig.savefig(out / "figures/capacity_vs_performance.png", dpi=150); plt.close(fig)
    # 3 patient-level distribution
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [pp[m].pos_dice.dropna().to_numpy() for m in models]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(models) + 1)); ax.set_xticklabels(models)
    for i, d in enumerate(data):
        ax.scatter(np.random.default_rng(0).normal(i + 1, 0.04, len(d)), d, s=12, alpha=0.5, color=col[models[i]])
    ax.set_ylabel("patient-level positive-slice Dice (test)")
    fig.tight_layout(); fig.savefig(out / "figures/patient_level_dice.png", dpi=150); plt.close(fig)
    # 4 lesion-size subgroups
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = size_agg[size_agg.model == m]
        x = np.arange(len(g)) + i * w
        ax[0].bar(x, g.dice, w, yerr=g.dice_sd, color=col[m], label=m, capsize=2)
        ax[1].bar(x, g.detected, w, color=col[m], label=m)
    n_lab = [f"{l}\nn={int(n)}" for l, n in zip(labels, size_agg[size_agg.model == models[0]].n)]
    for x in ax:
        x.set_xticks(np.arange(len(labels)) + w * (len(models) - 1) / 2); x.set_xticklabels(n_lab); x.set_xlabel("lesion area (pixels)")
    ax[0].set_ylabel("positive-slice Dice"); ax[1].set_ylabel("fraction with any overlap (TP>0)"); ax[0].legend()
    fig.tight_layout(); fig.savefig(out / "figures/lesion_size_subgroups.png", dpi=150); plt.close(fig)

    summary = {"margin": a.margin, "bootstrap": comp.to_dict("records"), "n_seeds": {m: sum(1 for k in S if k[0] == m) for m in models}}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print((out / "main_results.md").read_text())
    print("\n", comp.to_string(index=False))
    print("\nSize subgroups:\n", size_agg.to_string(index=False))


if __name__ == "__main__":
    main()
