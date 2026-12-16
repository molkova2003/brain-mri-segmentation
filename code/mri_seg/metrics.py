"""Metrics (pure numpy / pandas, no torch) following the course protocol.

Per-slice convention (identical for every method): Dice = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN),
with BOTH empty -> 1 and only ONE empty -> 0 (the latter falls out of the formula).
Positive-slice metrics are always reported separately.

A "counts" DataFrame has one row per slice with columns:
    image_path, patient_id, tp, fp, fn   (pixel counts at the ORIGINAL 256x256 resolution)
"""
import numpy as np
import pandas as pd


def add_slice_metrics(df):
    df = df.copy()
    tp, fp, fn = (df[c].to_numpy(dtype=np.float64) for c in ("tp", "fp", "fn"))
    dd, di = 2 * tp + fp + fn, tp + fp + fn
    df["gt_area"] = (tp + fn).astype(np.int64)
    df["pred_area"] = (tp + fp).astype(np.int64)
    df["dice"] = np.where(dd == 0, 1.0, 2 * tp / np.maximum(dd, 1))
    df["iou"] = np.where(di == 0, 1.0, tp / np.maximum(di, 1))
    return df


def per_patient_table(df):
    """One row per patient: slice-averaged positive Dice, pooled Dice, empty-slice FP rate."""
    d = add_slice_metrics(df) if "dice" not in df else df
    rows = []
    for pid, g in d.groupby("patient_id", sort=True):
        pos, emp = g[g.gt_area > 0], g[g.gt_area == 0]
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        rows.append({
            "patient_id": pid, "n_slices": len(g), "n_pos": len(pos),
            "pos_dice": pos.dice.mean() if len(pos) else np.nan,
            "pos_iou": pos.iou.mean() if len(pos) else np.nan,
            "pooled_dice": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0,
            "empty_fp_rate": (emp.pred_area > 0).mean() if len(emp) else np.nan,
        })
    return pd.DataFrame(rows).set_index("patient_id")


def summarize(df):
    """All headline metrics for one model on one split (dict of floats)."""
    d = add_slice_metrics(df)
    pos, emp = d[d.gt_area > 0], d[d.gt_area == 0]
    tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
    pp = per_patient_table(d)
    out = {
        "n_slices": int(len(d)), "n_pos": int(len(pos)), "n_empty": int(len(emp)),
        "n_patients": int(d.patient_id.nunique()),
        # overall overlap
        "fg_dice_pooled": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0,
        "fg_iou_pooled": float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 1.0,
        "slice_dice_mean": float(d.dice.mean()),     # all slices, both-empty=1 convention
        "slice_iou_mean": float(d.iou.mean()),
        # positive slices (primary)
        "pos_dice_mean": float(pos.dice.mean()) if len(pos) else float("nan"),
        "pos_dice_median": float(pos.dice.median()) if len(pos) else float("nan"),
        "pos_iou_mean": float(pos.iou.mean()) if len(pos) else float("nan"),
        "pos_miss_rate": float((pos.pred_area == 0).mean()) if len(pos) else float("nan"),
        # empty slices
        "empty_fp_rate": float((emp.pred_area > 0).mean()) if len(emp) else float("nan"),
        "empty_fp_pixels_mean": float(emp.pred_area.mean()) if len(emp) else float("nan"),
        "empty_fp_pixels_median": float(emp.pred_area.median()) if len(emp) else float("nan"),
        "empty_fp_pixels_total": int(emp.pred_area.sum()),
        # patient level (patients with >=1 positive slice for the Dice rows)
        "patient_pos_dice_mean": float(pp.pos_dice.mean()),
        "patient_pos_dice_std": float(pp.pos_dice.std()),
        "patient_pos_dice_median": float(pp.pos_dice.median()),
        "patient_pos_dice_min": float(pp.pos_dice.min()),
        "patient_pooled_dice_mean": float(pp.pooled_dice.mean()),
        "patient_empty_fp_rate_mean": float(pp.empty_fp_rate.mean()),
    }
    return out


def paired_patient_bootstrap(pp_a, pp_b, col="pos_dice", n_boot=10000, seed=0):
    """Mean difference (a - b) over patients with a percentile 95% CI from resampling PATIENTS
    (slices of one patient are correlated, so the patient is the resampling unit)."""
    idx = pp_a.index.intersection(pp_b.index)
    diff = (pp_a.loc[idx, col] - pp_b.loc[idx, col]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_patients": int(len(diff)), "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)}
