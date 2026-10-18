"""Usage: python -m src.inference --model pretrained_resnet34 [--hires]
Loads outputs/<model>.pth, tunes per-class threshold + min-area on validation, writes outputs/submission.csv.
Use --hires only if the checkpoint was trained without maxpool (ResNet models)."""
import argparse, cv2
import numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from .utils import *
from models import get_model

USE_AMP = device.type == "cuda"

def tta_probs(model, x):
    """Average of original, horizontal-flip and vertical-flip predictions."""
    with torch.autocast("cuda", enabled=USE_AMP):
        p = torch.sigmoid(model(x)).float()
        p = (p + torch.sigmoid(model(x.flip(3))).float().flip(3) + torch.sigmoid(model(x.flip(2))).float().flip(2)) / 3
    return p

def post(p, t, ma):
    """Threshold, then drop connected components smaller than ma pixels."""
    b = (p >= t).astype(np.uint8)
    if ma <= 0 or not b.any(): return b
    n, l, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = st[:, 4] >= ma; keep[0] = False
    return keep[l].astype(np.uint8)

def tune(model, val_loader):
    """Per-class threshold and min-area chosen on the validation split."""
    VP, VT = [], []
    with torch.no_grad():
        for x, m in val_loader: VP.append(tta_probs(model, x).half().cpu()); VT.append((m > 0.5).cpu())
    VP, VT = torch.cat(VP).numpy(), torch.cat(VT).numpy(); cfg = {}
    for c, name in enumerate(DEFECT_TYPES):
        g = VT[:, c].reshape(len(VT), -1).sum(1); posm = g > 0; bs = -1
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            for ma in [0, 50, 100, 200, 400, 800, 1200, 2000]:
                fd, ok = [], 0
                for i in range(len(VP)):
                    pr = post(VP[i, c].astype(np.float32), t, ma).astype(bool); pp = pr.sum()
                    if posm[i]: fd.append(2.0 * (pr & VT[i, c]).sum() / (pp + g[i]))
                    elif pp == 0: ok += 1
                sc = 0.7 * np.mean(fd) + 0.3 * ok / (~posm).sum()
                if sc > bs: bs, cfg[c] = sc, (t, ma)
        print(name, cfg[c], round(bs, 4))
    return cfg

def main(name, hires):
    model = get_model(name)
    if hires and hasattr(model, "maxpool"): model.maxpool = torch.nn.Identity()
    model.load_state_dict(torch.load(OUT_DIR / f"{name}.pth", map_location=device))
    model.to(device).eval()
    mt, ids, labels, tr, va = load_tables(); cache = build_cache(ids, mt)
    cfg = tune(model, Loader(va, BATCH_SIZE, False, cache))
    sample = pd.read_csv(BASE / "sample_submission.csv", dtype={"image_id": str}, keep_default_na=False)
    test_ids = sample["image_id"].drop_duplicates().tolist(); pred = {}
    with torch.no_grad():
        for s in tqdm(range(0, len(test_ids), 8)):
            b = test_ids[s:s + 8]
            x = torch.stack([load_img(TEST_DIR / f"{i}.jpg") for i in b]).to(device)
            p = tta_probs(model, x).cpu().numpy()
            for i, iid in enumerate(b):
                for c, cat in enumerate(DEFECT_TYPES):
                    e = rle_encode(post(p[i, c], *cfg[c])); pred[(iid, cat)] = e if e else " "
    sample["mask_rle"] = [pred.get((str(i), c), " ") for i, c in zip(sample["image_id"], sample["defect_type"])]
    sample.to_csv(OUT_DIR / "submission.csv", index=False)
    print("non-empty:", sum(x.strip() != "" for x in sample["mask_rle"]), "of", len(sample))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--hires", action="store_true")
    a = ap.parse_args(); main(a.model, a.hires)