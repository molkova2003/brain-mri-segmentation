"""Train one U-Net configuration with validation-only checkpoint / threshold selection."""
import argparse
import json
import platform
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_all
from .losses import BCEDiceLoss
from .metrics import summarize
from .models import MODEL_WIDTHS, build_model, count_gflops, count_params

THRESHOLDS = [round(t, 2) for t in np.arange(0.2, 0.81, 0.05)]


@dataclass
class TrainConfig:
    model: str = "standard"
    lr: float = 1e-3
    seed: int = 0
    epochs: int = 40
    patience: int = 10            # early stopping on the validation selection metric
    batch_size: int = 16
    weight_decay: float = 0.0
    augment: bool = False         # flips; off by default so capacity is the only varied factor
    select_metric: str = "slice_dice_mean"   # validation metric for checkpoint / lr / threshold selection
    amp: bool = True
    data_root: str = "/content/mri_dataset/dataset"
    cache_dir: str = "/content/mri_cache"
    out_dir: str = "runs/tmp"
    sched_patience: int = 4       # ReduceLROnPlateau (same for all models)
    sched_factor: float = 0.5


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def predict_probs(model, data, device, bs=32, amp=True):
    """Sigmoid probabilities for a whole split, float16 on `device`: [N,H,W]."""
    model.eval()
    out = []
    for i in range(0, len(data), bs):
        x, _ = data.batch(torch.arange(i, min(i + bs, len(data))))
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        out.append(torch.sigmoid(logits.float()).squeeze(1).half())
    return torch.cat(out)


@torch.no_grad()
def counts_from_probs(probs, data, thr):
    """TP/FP/FN pixel counts per slice -> DataFrame with image_path / patient_id (original 256x256 masks)."""
    pred = probs.float() > thr
    gt = data.masks.bool()
    tp = (pred & gt).sum((1, 2)).cpu().numpy()
    fp = (pred & ~gt).sum((1, 2)).cpu().numpy()
    fn = (~pred & gt).sum((1, 2)).cpu().numpy()
    df = data.df[["image_path", "patient_id"]].copy()
    df["tp"], df["fp"], df["fn"] = tp.astype(np.int64), fp.astype(np.int64), fn.astype(np.int64)
    return df


def hardware_info(device):
    info = {"torch": torch.__version__, "python": platform.python_version(), "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def train_run(cfg: TrainConfig, data=None, stats=None):
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    set_seed(cfg.seed)
    if data is None:
        data, stats = load_all(cfg.data_root, cfg.cache_dir, device, splits=("train", "val"))
    json.dump(stats, open(out / "channel_stats.json", "w"))
    json.dump(asdict(cfg), open(out / "config.json", "w"), indent=2)

    model = build_model(cfg.model).to(device)
    n_params, gflops = count_params(model), count_gflops(model)
    criterion = BCEDiceLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg.sched_factor, patience=cfg.sched_patience)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = torch.Generator().manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train, val = data["train"], data["val"]
    hist, best, best_epoch, bad = [], -1.0, -1, 0
    train_time = 0.0
    t_start = time.time()
    time_to_best = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        _sync(device)
        t0 = time.time()
        perm = torch.randperm(len(train), generator=rng)
        losses = []
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:   # BatchNorm needs >1 sample
                continue
            x, y = train.batch(idx, augment=cfg.augment, rng=rng)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        _sync(device)
        ep_time = time.time() - t0
        train_time += ep_time

        s = summarize(counts_from_probs(predict_probs(model, val, device, amp=use_amp), val, 0.5))
        cur = s[cfg.select_metric]
        sched.step(cur)
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "epoch_time_s": ep_time,
                     "lr": opt.param_groups[0]["lr"], "val_select": cur, "val_pos_dice": s["pos_dice_mean"],
                     "val_fg_dice": s["fg_dice_pooled"], "val_empty_fp_rate": s["empty_fp_rate"]})
        print(f"[{cfg.model} lr={cfg.lr:g} s={cfg.seed}] ep {epoch:3d} loss {hist[-1]['train_loss']:.4f} "
              f"val {cfg.select_metric} {cur:.4f} posDice {s['pos_dice_mean']:.4f} fpRate {s['empty_fp_rate']:.3f} "
              f"({ep_time:.0f}s)", flush=True)
        if cur > best:
            best, best_epoch, bad = cur, epoch, 0
            time_to_best = train_time
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                print("early stop", flush=True)
                break
    wall = time.time() - t_start
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    # ---- frozen checkpoint, threshold chosen on VALIDATION only ----
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    probs = predict_probs(model, val, device, amp=use_amp)
    sweep = []
    for t in THRESHOLDS:
        sm = summarize(counts_from_probs(probs, val, t))
        sweep.append({"threshold": t, **{k: sm[k] for k in ("slice_dice_mean", "pos_dice_mean", "fg_dice_pooled", "empty_fp_rate")}})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(out / "val_threshold_sweep.csv", index=False)
    top = sweep_df[cfg.select_metric].max()
    cands = sweep_df[sweep_df[cfg.select_metric] >= top - 1e-12]
    thr = float(cands.iloc[(cands.threshold - 0.5).abs().to_numpy().argsort()].iloc[0].threshold)  # tie -> closest to 0.5
    val_counts = counts_from_probs(probs, val, thr)
    val_counts.to_csv(out / "val_counts.csv", index=False)
    val_summary = summarize(val_counts)

    # inference speed (forward only, data already on device)
    _sync(device)
    predict_probs(model, val, device, amp=use_amp)  # warm-up
    _sync(device)
    t0 = time.time()
    predict_probs(model, val, device, amp=use_amp)
    _sync(device)
    infer_ms = (time.time() - t0) / len(val) * 1000

    res = {
        "config": asdict(cfg), "widths": MODEL_WIDTHS[cfg.model], "params": n_params, "gflops_per_slice": gflops,
        "train_time_s": train_time, "wall_time_s": wall, "time_to_best_s": time_to_best,
        "epochs_run": len(hist), "best_epoch": best_epoch, "best_val_select_at_0.5": best,
        "threshold": thr, "val_summary": val_summary, "inference_ms_per_slice": infer_ms,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None,
        "hardware": hardware_info(device),
    }
    json.dump(res, open(out / "results.json", "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    for f in TrainConfig.__dataclass_fields__.values():
        if f.type is bool:
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, default=f.default)
    a = vars(ap.parse_args())
    print(json.dumps(train_run(TrainConfig(**a))["val_summary"], indent=2))


if __name__ == "__main__":
    main()
