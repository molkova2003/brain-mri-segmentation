"""Frozen-method evaluation on the TEST split (call only after configs/thresholds are frozen),
plus the always-empty-mask reference (needs no model)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_all, load_split
from .metrics import summarize
from .models import build_model
from .train import counts_from_probs, predict_probs


def evaluate_run(run_dir, data_root, cache_dir, split="test", data=None):
    run = Path(run_dir)
    res = json.load(open(run / "results.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if data is None:
        data, _ = load_all(data_root, cache_dir, device, splits=("train", split))  # stats re-fitted on train only
    d = data[split]
    model = build_model(res["config"]["model"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    thr = res["threshold"]                                   # chosen on validation
    counts = counts_from_probs(predict_probs(model, d, device, amp=res["config"]["amp"]), d, thr)
    counts.to_csv(run / f"{split}_counts.csv", index=False)
    summ = summarize(counts)
    json.dump({"split": split, "threshold": thr, "summary": summ}, open(run / f"{split}_metrics.json", "w"), indent=2)
    return summ


def evaluate_empty_baseline(data_root, cache_dir, out_dir, splits=("val", "test")):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s in splits:
        _, masks, df = load_split(data_root, s, cache_dir)
        c = df[["image_path", "patient_id"]].copy()
        c["tp"] = 0
        c["fp"] = 0
        c["fn"] = masks.reshape(len(masks), -1).sum(1).astype(np.int64)
        c.to_csv(out / f"{s}_counts.csv", index=False)
        res[s] = summarize(c)
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    return res
