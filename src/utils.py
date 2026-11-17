"""Shared utilities: config, decoder block, data loading, loss, metrics."""
import os, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

# ---------------- config ----------------
BASE = Path(os.environ.get("DATA_DIR", "/kaggle/input/competitions/industrial-surface-defect-detection/public"))
TRAIN_DIR, TEST_DIR = BASE / "train", BASE / "test"
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs")); OUT_DIR.mkdir(exist_ok=True)
DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800
SEED, BATCH_SIZE = 42, 8
WANDB_ENTITY = "24f1002781-dl-genai-project"
WANDB_PROJECT = "24f1002781-dl-genai-project"

RUNS = {
    "scratch_resnet34":    dict(epochs=30, enc_lr=5e-4, dec_lr=5e-4, pretrained=False),
    "pretrained_resnet34": dict(epochs=10, enc_lr=1e-4, dec_lr=3e-4, pretrained=True),
    "efficientnet_b0":     dict(epochs=10, enc_lr=1e-4, dec_lr=3e-4, pretrained=True),
    "convnextv2_tiny_fpn": dict(epochs=10, enc_lr=1e-4, dec_lr=3e-4, pretrained=True),
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# ---------------- decoder block ----------------
def conv_block(i, o):
    """Conv-BN-ReLU twice: the basic U-Net decoder block."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

# ---------------- RLE ----------------
def rle_decode(rle, height=H, width=W):
    """Column-major, 1-indexed RLE -> binary mask."""
    m = np.zeros(height * width, dtype=np.uint8)
    if rle is None or not str(rle).strip(): return m.reshape(width, height).T
    v = np.asarray(str(rle).split(), dtype=np.int64)
    for s, l in zip(v[0::2] - 1, v[1::2]): m[s:s + l] = 1
    return m.reshape(width, height).T

def rle_encode(mask):
    p = np.concatenate([[0], np.asarray(mask, dtype=np.uint8).T.flatten(), [0]])
    c = np.where(p[1:] != p[:-1])[0] + 1; c[1::2] -= c[::2]
    return " ".join(map(str, c))

# ---------------- data ----------------
def load_tables():
    """Pivot train.csv, build labels, make the combination-stratified 80/20 split."""
    df = pd.read_csv(BASE / "train.csv", keep_default_na=False)
    df["mask_rle"] = df["mask_rle"].astype(str).str.strip()
    mt = df.pivot(index="image_id", columns="defect_type", values="mask_rle").reindex(columns=DEFECT_TYPES).fillna("")
    mt.index = mt.index.astype(str)
    ids = mt.index.to_numpy()
    labels = (mt[DEFECT_TYPES] != "").astype(np.uint8)
    combo = labels.apply(lambda r: "+".join(c for c, v in zip(DEFECT_TYPES, r) if v) or "clean", axis=1)
    vc = combo.value_counts(); combo = combo.where(combo.map(vc) >= 2, "rare")
    tr, va = train_test_split(ids, test_size=0.2, random_state=SEED, stratify=combo.to_numpy())
    return mt, ids, labels, tr, va

def build_cache(ids, mask_table):
    """Load all images and masks into RAM as uint8."""
    N = len(ids)
    IMG = torch.zeros(N, 3, H, W, dtype=torch.uint8); MSK = torch.zeros(N, 4, H, W, dtype=torch.uint8)
    for k, iid in enumerate(tqdm(ids, desc="cache")):
        with Image.open(TRAIN_DIR / f"{iid}.jpg") as im:
            IMG[k] = torch.from_numpy(np.asarray(im.convert("RGB")).transpose(2, 0, 1).copy())
        row = mask_table.loc[iid]
        for c, d in enumerate(DEFECT_TYPES):
            if row[d]: MSK[k, c] = torch.from_numpy(rle_decode(row[d]).copy())
    return IMG, MSK, {k: i for i, k in enumerate(ids)}

class Loader:
    """Batch loader: defect images sampled 3x more often; flips/brightness/shift augmentation on GPU."""
    def __init__(self, ids, bs, train, cache):
        self.IMG, self.MSK, self.pos_of = cache
        self.idx = np.array([self.pos_of[str(i)] for i in ids]); self.bs, self.train = bs, train
        self.p = np.where(self.MSK[self.idx].flatten(1).amax(1).numpy() > 0, 3.0, 1.0); self.p /= self.p.sum()
    def __len__(self): return (len(self.idx) + self.bs - 1) // self.bs
    def __iter__(self):
        ix = np.random.choice(self.idx, len(self.idx), p=self.p) if self.train else self.idx
        for i in range(0, len(ix), self.bs):
            b = torch.from_numpy(ix[i:i + self.bs])
            x = ((self.IMG[b].to(device).float() / 255) - MEAN) / STD; m = self.MSK[b].to(device).float()
            if self.train:
                if random.random() < .5: x, m = x.flip(3), m.flip(3)
                if random.random() < .5: x, m = x.flip(2), m.flip(2)
                n = len(b)
                x = x * torch.empty(n, 1, 1, 1, device=device).uniform_(.85, 1.15) + torch.empty(n, 1, 1, 1, device=device).uniform_(-.15, .15)
                sh = random.randint(-60, 60); x, m = x.roll(sh, 3), m.roll(sh, 3)
            yield x, m

def load_img(path):
    """Load and normalise one test image."""
    with Image.open(path) as im: a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    a = (a - MEAN.cpu().numpy().reshape(1, 1, 3)) / STD.cpu().numpy().reshape(1, 1, 3)
    return torch.from_numpy(a.transpose(2, 0, 1).copy()).float()

# ---------------- loss ----------------
def make_loss(labels, dev):
    """0.5 * class-weighted BCE + 0.5 * Dice (positive pairs only)."""
    pc = labels.sum(0).to_numpy(dtype=np.float32)
    pw = np.clip(np.sqrt((len(labels) - pc) / np.maximum(pc, 1)), 1, 8)
    pos_w = torch.tensor(pw, device=dev).view(1, 4, 1, 1)
    def seg_loss(logits, t):
        bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pos_w)
        p = torch.sigmoid(logits)
        inter = (p * t).sum((2, 3)); den = p.sum((2, 3)) + t.sum((2, 3))
        dice = (2 * inter + 1) / (den + 1); pos = t.sum((2, 3)) > 0
        dl = (1 - dice[pos]).mean() if pos.any() else p.sum() * 0
        return 0.5 * bce + 0.5 * dl
    return seg_loss

# ---------------- metrics ----------------
def pr_metrics(model, loader, dev, use_amp, t=0.5):
    """Pixel-level precision/recall/F1/accuracy, overall and per class."""
    model.eval(); tp = torch.zeros(4, device=dev); fp, fn, tn = tp.clone(), tp.clone(), tp.clone()
    with torch.no_grad():
        for x, m in loader:
            with torch.autocast("cuda", enabled=use_amp): p = torch.sigmoid(model(x)).float()
            pr, tr = p >= t, m > 0.5
            tp += (pr & tr).sum((0, 2, 3)); fp += (pr & ~tr).sum((0, 2, 3))
            fn += (~pr & tr).sum((0, 2, 3)); tn += (~pr & ~tr).sum((0, 2, 3))
    e = 1e-9; P = tp.sum() / (tp.sum() + fp.sum() + e); R = tp.sum() / (tp.sum() + fn.sum() + e)
    out = dict(precision=P.item(), recall=R.item(), f1=(2 * P * R / (P + R + e)).item(),
               accuracy=((tp.sum() + tn.sum()) / (tp + fp + fn + tn).sum()).item())
    cf1 = 2 * tp / (2 * tp + fp + fn + e); cp = tp / (tp + fp + e)
    for i, d in enumerate(DEFECT_TYPES): out[f"f1_{d}"] = cf1[i].item(); out[f"precision_{d}"] = cp[i].item()
    return out