"""Data loading for the LGG Brain MRI project.

* Uses the instructor-provided manifests (train/val/test_manifest.csv) -> patient-disjoint split.
* Images are read once, cached as uint8 arrays, and (optionally) kept on the GPU.
* Normalisation statistics are fitted on the TRAINING split only.
* Masks are binarised (nonzero -> 1) and always stay aligned with their image.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ("train", "val", "test")
CHANNEL_NAMES = ["pre-contrast", "FLAIR", "post-contrast"]


def _norm(p):
    return str(p).replace("\\", "/")


def patient_from_path(p):
    """<split>/<patient>/images/<file>.tif -> <patient>"""
    parts = PurePosixPath(_norm(p)).parts
    for i, x in enumerate(parts):
        if x in ("images", "masks") and i > 0:
            return parts[i - 1]
    return parts[-3] if len(parts) >= 3 else "unknown"


def load_manifest(data_root, split):
    df = pd.read_csv(Path(data_root) / f"{split}_manifest.csv")
    for c in ("image_path", "mask_path"):
        if c not in df.columns:
            raise ValueError(f"{split}_manifest.csv has no column '{c}' (columns: {list(df.columns)})")
    df["image_path"] = df["image_path"].map(_norm)
    df["mask_path"] = df["mask_path"].map(_norm)
    if "patient_id" not in df.columns:
        df["patient_id"] = df["image_path"].map(patient_from_path)
    return df.reset_index(drop=True)


def _read_pair(root, row):
    img = np.array(Image.open(Path(root) / row.image_path).convert("RGB"), dtype=np.uint8)  # H,W,3
    msk = np.array(Image.open(Path(root) / row.mask_path).convert("L")) > 0                    # H,W bool
    if img.shape[:2] != msk.shape:
        raise ValueError(f"image/mask shape mismatch for {row.image_path}: {img.shape} vs {msk.shape}")
    return img.transpose(2, 0, 1), msk.astype(np.uint8)


def load_split(data_root, split, cache_dir=None):
    """Returns (images uint8 [N,3,H,W], masks uint8 [N,H,W] in {0,1}, manifest DataFrame)."""
    df = load_manifest(data_root, split)
    key = hashlib.md5("|".join(df.image_path).encode() + "|".join(df.mask_path).encode()).hexdigest()
    cache_file = Path(cache_dir) / f"{split}_{key[:10]}.npz" if cache_dir else None
    if cache_file is not None and cache_file.exists():
        z = np.load(cache_file)
        return z["images"], z["masks"], df
    imgs, msks = [], []
    for row in df.itertuples(index=False):
        i, m = _read_pair(data_root, row)
        imgs.append(i)
        msks.append(m)
    images, masks = np.stack(imgs), np.stack(msks)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, images=images, masks=masks)
    return images, masks, df


def check_patient_disjoint(dfs):
    """dfs: dict split -> manifest. Raises if any patient appears in two splits."""
    sets = {k: set(v.patient_id) for k, v in dfs.items()}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            both = sets[names[i]] & sets[names[j]]
            if both:
                raise AssertionError(f"Patient leakage between {names[i]} and {names[j]}: {sorted(both)[:5]}")
    return True


def fit_channel_stats(train_images):
    """Per-channel mean/std on the training split only (pixel values scaled to [0,1])."""
    n = 0
    s = np.zeros(3)
    s2 = np.zeros(3)
    for i in range(0, len(train_images), 256):
        x = train_images[i:i + 256].astype(np.float64) / 255.0
        s += x.sum(axis=(0, 2, 3))
        s2 += (x ** 2).sum(axis=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return mean.tolist(), std.tolist()


class GPUData:
    """Whole split held as uint8 tensors on `device`; batches are normalised (and augmented) on the fly."""

    def __init__(self, images, masks, df, mean, std, device):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.images = torch.from_numpy(images).to(self.device)           # uint8 N,3,H,W
        self.masks = torch.from_numpy(masks).to(self.device)             # uint8 N,H,W
        self.df = df
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def __len__(self):
        return self.images.shape[0]

    def batch(self, idx, augment=False, rng=None):
        """idx: LongTensor/list of indices. Returns x [B,3,H,W] float, y [B,1,H,W] float."""
        torch = self.torch
        idx = torch.as_tensor(idx, device=self.device)
        x = (self.images[idx].float() / 255.0 - self.mean) / self.std
        y = self.masks[idx].float().unsqueeze(1)
        if augment:  # horizontal / vertical flips applied identically to image and mask
            B = x.shape[0]
            r = torch.rand(2, B, generator=rng) if rng is not None else torch.rand(2, B)
            hf = (r[0] < 0.5).to(self.device).view(B, 1, 1, 1)
            vf = (r[1] < 0.5).to(self.device).view(B, 1, 1, 1)
            x = torch.where(hf, x.flip(3), x)
            y = torch.where(hf, y.flip(3), y)
            x = torch.where(vf, x.flip(2), x)
            y = torch.where(vf, y.flip(2), y)
        return x, y


def load_all(data_root, cache_dir, device, splits=SPLITS, stats_path=None):
    """Loads splits, fits stats on train, returns dict split -> GPUData and the stats."""
    raw = {s: load_split(data_root, s, cache_dir) for s in splits}
    check_patient_disjoint({s: raw[s][2] for s in splits})
    if "train" in raw:
        mean, std = fit_channel_stats(raw["train"][0])
    else:
        mean, std = json.load(open(stats_path))["mean"], json.load(open(stats_path))["std"]
    out = {s: GPUData(raw[s][0], raw[s][1], raw[s][2], mean, std, device) for s in splits}
    return out, {"mean": mean, "std": std}
