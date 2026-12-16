"""Sanity tests for the metric conventions.   python -m pytest tests  (or python tests/test_metrics.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from mri_seg.metrics import add_slice_metrics, paired_patient_bootstrap, per_patient_table, summarize


def counts(rows):
    return pd.DataFrame([{"image_path": f"p{i}", "patient_id": pid, "tp": tp, "fp": fp, "fn": fn}
                         for i, (pid, tp, fp, fn) in enumerate(rows)])


def test_conventions():
    d = add_slice_metrics(counts([("a", 0, 0, 0),      # both empty -> 1
                                  ("a", 0, 5, 0),      # GT empty, pred non-empty -> 0
                                  ("a", 0, 0, 7),      # GT non-empty, pred empty -> 0
                                  ("a", 8, 2, 2)]))    # Dice = 16/20, IoU = 8/12
    assert np.allclose(d.dice, [1, 0, 0, 0.8]) and np.allclose(d.iou, [1, 0, 0, 8 / 12])


def test_always_empty_baseline():
    s = summarize(counts([("a", 0, 0, 0)] * 6 + [("a", 0, 0, 10)] * 4))
    assert s["pos_dice_mean"] == 0 and abs(s["slice_dice_mean"] - 0.6) < 1e-9 and s["empty_fp_rate"] == 0


def test_summary_fields():
    s = summarize(counts([("a", 8, 2, 2), ("a", 0, 3, 0), ("b", 5, 0, 5), ("b", 0, 0, 0)]))
    assert s["n_pos"] == 2 and s["n_empty"] == 2 and s["empty_fp_rate"] == 0.5
    assert abs(s["pos_dice_mean"] - (0.8 + 2 * 5 / 15) / 2) < 1e-9
    pp = per_patient_table(counts([("a", 8, 2, 2), ("b", 0, 0, 5)]))
    assert list(pp.pos_dice.round(3)) == [0.8, 0.0]


def test_bootstrap():
    a = pd.DataFrame({"pos_dice": [0.8, 0.7, 0.9, 0.6]}, index=list("wxyz"))
    b = a - 0.05
    r = paired_patient_bootstrap(a, b, n_boot=500)
    assert abs(r["mean_diff"] - 0.05) < 1e-9 and r["ci_low"] > 0.04


if __name__ == "__main__":
    for f in (test_conventions, test_always_empty_baseline, test_summary_fields, test_bootstrap):
        f(); print("ok", f.__name__)
