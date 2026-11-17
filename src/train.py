"""Usage: python -m src.train --model pretrained_resnet34
Models: scratch_resnet34, pretrained_resnet34, efficientnet_b0, convnextv2_tiny_fpn. Needs WANDB_API_KEY env variable."""
import argparse, random, time
import importlib
import numpy as np, torch, torch.nn as nn

wandb = importlib.import_module("wandb")
from .utils import *
from models import get_model

ENC = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "encoder")

def main(name):
    cfg = RUNS[name]; USE_AMP = device.type == "cuda"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    mt, ids, labels, tr, va = load_tables(); cache = build_cache(ids, mt)
    train_loader, val_loader = Loader(tr, BATCH_SIZE, True, cache), Loader(va, BATCH_SIZE, False, cache)
    seg_loss = make_loss(labels, device)
    model = get_model(name).to(device).to(memory_format=torch.channels_last)

    wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, reinit=True,
               config=dict(arch=name, pretrained=cfg["pretrained"], epochs=cfg["epochs"], batch_size=BATCH_SIZE,
                           enc_lr=cfg["enc_lr"], dec_lr=cfg["dec_lr"], threshold=0.5, hires=False))
    # encoder/decoder split by parameter identity (works for ConvNeXt, whose names start with "m.encoder")
    if name == "convnextv2_tiny_fpn":
        enc_ids = {id(p) for p in model.encoder.parameters()}               # ConvNeXt: encoder given by smp
    else:
        enc_ids = {id(p) for n, p in model.named_parameters() if n.split(".")[0] in ENC}   # ResNet / EfficientNet: by name
    enc = [p for p in model.parameters() if id(p) in enc_ids]               # encoder parameters
    dec = [p for p in model.parameters() if id(p) not in enc_ids]           # decoder + head parameters
    opt = torch.optim.AdamW([{"params": enc, "lr": cfg["enc_lr"]}, {"params": dec, "lr": cfg["dec_lr"]}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best = None
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time(); model.train(); tl = 0
        for x, m in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=USE_AMP): loss = seg_loss(model(x), m)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); tl += loss.item() * x.size(0)
        sched.step()
        r = pr_metrics(model, val_loader, device, USE_AMP); r["epoch"] = ep; r["train_loss"] = tl / len(tr)
        wandb.log(r)
        print(f"{name} ep{ep} loss {r['train_loss']:.4f} P {r['precision']:.4f} R {r['recall']:.4f} "
              f"F1 {r['f1']:.4f} acc {r['accuracy']:.4f} {(time.time()-t0)/60:.1f}min")
        if best is None or r["f1"] > best["f1"]:
            best = dict(r); torch.save(model.state_dict(), OUT_DIR / f"{name}.pth")
    for k, v in best.items(): wandb.summary["best_" + k] = v
    wandb.finish()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(RUNS))
    main(ap.parse_args().model)