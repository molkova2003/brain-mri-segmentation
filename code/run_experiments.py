"""Orchestrates the whole study.   python run_experiments.py --stage all

 tune   : for each model, train seed[0] over an identical LR grid; pick LR per model on VALIDATION.
 seeds  : train remaining seeds at each model's chosen LR (stability check).
 test   : write frozen.json, then evaluate frozen checkpoints on TEST (+ always-empty baseline).
 analyze: tables, patient-level bootstrap, size-subgroup analysis, figures (analyze.py).
"""
import argparse
import json
import time
from pathlib import Path

from mri_seg.train import TrainConfig, train_run


def run_dir(root, model, lr, seed):
    return Path(root) / "runs" / f"{model}_lr{lr:g}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["tune", "seeds", "test", "analyze", "all"])
    ap.add_argument("--data-root", default="/content/mri_dataset/dataset")
    ap.add_argument("--cache-dir", default="/content/mri_cache")
    ap.add_argument("--out", default="results_root")
    ap.add_argument("--models", nargs="+", default=["light", "standard", "mid"])
    ap.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-3])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--select-metric", default="slice_dice_mean")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, 1 LR, 2 seeds")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.lrs, a.seeds, a.patience = 2, a.lrs[:1], a.seeds[:2], 2
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    stages = ["tune", "seeds", "test", "analyze"] if a.stage == "all" else [a.stage]

    def cfg(model, lr, seed):
        return TrainConfig(model=model, lr=lr, seed=seed, epochs=a.epochs, patience=a.patience, batch_size=a.batch_size,
                           select_metric=a.select_metric, augment=a.augment, data_root=a.data_root, cache_dir=a.cache_dir,
                           out_dir=str(run_dir(root, model, lr, seed)))

    cache = {}

    def ensure(model, lr, seed):
        d = run_dir(root, model, lr, seed)
        if (d / "results.json").exists():
            print(f"skip (done): {d}")
        else:
            if "data" not in cache:   # load train/val once, reuse for every run (test split is NOT loaded here)
                import torch
                from mri_seg.data import load_all
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                cache["data"], cache["stats"] = load_all(a.data_root, a.cache_dir, dev, splits=("train", "val"))
            train_run(cfg(model, lr, seed), data=cache["data"], stats=cache["stats"])
        return json.load(open(d / "results.json"))

    chosen_path = root / "tuning_summary.json"
    if "tune" in stages:
        summary = {}
        for m in a.models:
            rows = {}
            for lr in a.lrs:
                r = ensure(m, lr, a.seeds[0])
                rows[lr] = r["val_summary"][a.select_metric]
            best_lr = max(rows, key=rows.get)
            summary[m] = {"val_metric": a.select_metric, "val_by_lr": {str(k): v for k, v in rows.items()}, "chosen_lr": best_lr}
            print(f"{m}: chosen lr {best_lr:g}  ({rows})")
        json.dump(summary, open(chosen_path, "w"), indent=2)

    chosen = json.load(open(chosen_path)) if chosen_path.exists() else None
    if "seeds" in stages:
        for m in a.models:
            for s in a.seeds[1:]:
                ensure(m, chosen[m]["chosen_lr"], s)

    if "test" in stages:
        from mri_seg.evaluate_test import evaluate_empty_baseline, evaluate_run
        from mri_seg.data import load_all
        import torch
        frozen = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "select_metric": a.select_metric, "runs": {}}
        for m in a.models:
            for s in a.seeds:
                d = run_dir(root, m, chosen[m]["chosen_lr"], s)
                frozen["runs"][d.name] = {"model": m, "seed": s, "lr": chosen[m]["chosen_lr"],
                                          "threshold": json.load(open(d / "results.json"))["threshold"]}
        json.dump(frozen, open(root / "frozen.json", "w"), indent=2)   # written BEFORE any test evaluation
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data, _ = load_all(a.data_root, a.cache_dir, device, splits=("train", "test"))
        for name in frozen["runs"]:
            print("test eval:", name, evaluate_run(root / "runs" / name, a.data_root, a.cache_dir, data=data)["pos_dice_mean"])
        evaluate_empty_baseline(a.data_root, a.cache_dir, root / "baseline_empty")

    if "analyze" in stages:
        import subprocess, sys
        subprocess.run([sys.executable, "analyze.py", "--root", str(root)], check=True)


if __name__ == "__main__":
    main()
