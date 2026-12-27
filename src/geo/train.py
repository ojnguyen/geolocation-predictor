"""Trains model, saves best version

Stage 1: the pretrained backbone is frozen and only the new classification head learns.
Stage 2: the pretrained backbone is UNfrozen and the whole model learns (with a lower learning rate).

After every epoch, the model is scored on the validation photos.
- The version with the best GeoScore is kept, and a stage stops early if the score stops improving.

Needs: data/processed/ and configs/default.yaml
Saves: best.pt, cells.json, history.json, metrics.json and preds_val.csv

[COMMANDS]
    python -m src.geo.train
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import OSVDataset
from .geocells import build_cell_index, save_cell_index
from .losses import GeoLoss
from .metrics import haversine_np, summarize
from .model import GeoModel


def seed_all(s):
    """Seeds Python, NumPy and PyTorch for reproducibility."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, centroids, device):
    """Scores the model on validation photos."""
    model.eval() # turns off dropout and batchnorm updates (because evaluate isn't for training)
    dists = []
    for x, _, coords in tqdm(loader, desc="eval", leave=False):
        logits = model(x.to(device, non_blocking=True)) # Forward Pass
        pred = centroids[logits.argmax(1).cpu().numpy()]  # gets the lat/lon of the predicted geocell for each photo in x.
        c = coords.numpy() # True lat/lon coords
        dists.append(haversine_np(pred[:, 0], pred[:, 1], c[:, 0], c[:, 1])) # computes the distance between the predicted and true lat/lon for each photo in x
    return summarize(np.concatenate(dists))


def run_epoch(model, loader, loss_fn, opt, scaler, device, amp):
    """ONE EPOCH
    - Train on every photo once and return the average loss.
    """
    model.train() # turns on dropout and batchnorm updates (because run_epoch is for training)
    if not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()  # frozen stage: keep BN stats fixed
    tot, n = 0.0, 0
    for x, y, coords in tqdm(loader, desc="train", leave=False):
        x, y, coords = x.to(device, non_blocking=True), y.to(device), coords.to(device)

        # Forward Pass
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)

        # Compute Loss
        loss, _ = loss_fn(logits.float(), y, coords)  

        # Backward Pass
        opt.zero_grad(set_to_none=True) # Clear accumulated gradients
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tot += loss.item() * x.size(0)
        n += x.size(0)
    return tot / max(n, 1)


def main():
    """
    1. Set up the data and model
    2. Run both stages
    3. Save the results
    4. Write predictions on the validation set
    """

    # 1. Set up the data and model
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cell_column", default=None, help="override data.cell_column")
    ap.add_argument("--max_train", type=int, default=None, help="random train subset (smoke tests)")
    ap.add_argument("--max_val", type=int, default=None, help="random val subset (smoke tests)")
    for k, t in (("head_epochs", int), ("finetune_epochs", int), ("head_lr", float),
                 ("finetune_lr", float), ("lambda_haversine", float), ("label_smoothing", float),
                 ("out_dir", str)):
        ap.add_argument(f"--{k}", type=t, default=None, help="override train.<key>")
    ap.add_argument("--run_dir", default=None, help="exact checkpoint dir (default out_dir/<cell_column>)")
    ap.add_argument("--results_dir", default=None, help="history/preds/metrics dir (default run_dir)")
    ap.add_argument("--no_preds", action="store_true", help="skip writing preds_val.csv")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dc, tc = cfg["data"], cfg["train"]
    if args.cell_column:
        dc["cell_column"] = args.cell_column
    for k in ("head_epochs", "finetune_epochs", "head_lr", "finetune_lr", "lambda_haversine",
              "label_smoothing", "out_dir"):
        if getattr(args, k) is not None:
            tc[k] = getattr(args, k)
    seed_all(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = tc["amp"] and device.type == "cuda"
    out_dir = args.run_dir or os.path.join(tc["out_dir"], dc["cell_column"])
    results_dir = args.results_dir or out_dir
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_df = pd.read_csv(dc["train_csv"])
    cell_to_idx, centroids = build_cell_index(train_df, dc["cell_column"])
    cell_to_idx = {str(k): v for k, v in cell_to_idx.items()}
    save_cell_index(os.path.join(out_dir, "cells.json"), cell_to_idx, centroids)
    print(f"{len(cell_to_idx)} cells for {dc['cell_column']}")

    # Load the data
    def make_loader(csv, train):
        ds = OSVDataset(csv, dc["image_dir"], dc["cell_column"], cell_to_idx, train=train)
        limit = args.max_train if train else args.max_val
        if limit and limit < len(ds):
            ds = Subset(ds, torch.randperm(len(ds))[:limit].tolist())
        # train loader keeps its workers alive; val uses <=2 short-lived workers to cap RAM on Windows
        workers = dc["num_workers"] if train else min(2, dc["num_workers"])
        return DataLoader(ds, batch_size=tc["batch_size"], shuffle=train,
                          num_workers=workers, pin_memory=True,
                          persistent_workers=train and workers > 0)

    train_loader = make_loader(dc["train_csv"], True)
    val_loader = make_loader(dc["val_csv"], False)

    model = GeoModel(len(cell_to_idx), cfg["model"]["pretrained"]).to(device)
    loss_fn = GeoLoss(centroids, lam=tc["lambda_haversine"],
                      label_smoothing=tc.get("label_smoothing", 0.0),
                      smoothing_scale_km=tc.get("smoothing_scale_km", 2000.0)).to(device)
    scaler = torch.amp.GradScaler(enabled=amp)
    best_path = os.path.join(out_dir, "best.pt")

    # 2. Run both stages (train head, then finetune backbone)
    best, history = -1.0, []
    stages = [("head", True, tc["head_lr"], tc["head_epochs"]),
              ("finetune", False, tc["finetune_lr"], tc["finetune_epochs"])]
    for name, frozen, lr, epochs in stages:
        model.freeze_backbone(frozen)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=tc["weight_decay"])
        bad = 0
        for ep in range(epochs):
            tr_loss = run_epoch(model, train_loader, loss_fn, opt, scaler, device, amp)
            m = evaluate(model, val_loader, centroids, device)
            print(f"[{name} {ep}] loss={tr_loss:.4f} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
            history.append({"stage": name, "epoch": ep, "train_loss": tr_loss, **m})
            with open(os.path.join(results_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=1)
            ckpt = {"model": model.state_dict(), "metrics": m, "cfg": cfg, "stage": name, "epoch": ep}
            torch.save(ckpt, os.path.join(out_dir, "last.pt"))
            if m["geoscore"] > best:
                best, bad = m["geoscore"], 0
                torch.save(ckpt, best_path)
            else:
                bad += 1
                if bad >= tc["patience"]:
                    print("early stop")
                    break
        # roll back to best checkpoint before next stage / at end
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    print(f"best val geoscore {best:.1f}")

    # 3. Save the results
    best_ckpt = torch.load(best_path, map_location="cpu")
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump({"best_val": best_ckpt["metrics"], "stage": best_ckpt["stage"],
                   "epoch": best_ckpt["epoch"], "cell_column": dc["cell_column"],
                   "num_cells": len(cell_to_idx), "max_train": args.max_train, "train": tc}, f, indent=1)

    # 4. Write predictions on the validation set
    if not args.no_preds:
        val_ds = OSVDataset(dc["val_csv"], dc["image_dir"], dc["cell_column"], cell_to_idx, train=False)
        loader = DataLoader(val_ds, batch_size=tc["batch_size"], num_workers=dc["num_workers"])
        predict(model, loader, val_ds, centroids, device).to_csv(
            os.path.join(results_dir, "preds_val.csv"), index=False)


@torch.no_grad()
def predict(model, loader, ds, centroids, device):
    """Returns a table with the model's guess and error for every photo.
    
    Used for making preds_val.csv
    """
    model.eval()
    cells, confs = [], []
    for x, _, _ in tqdm(loader, desc="predict", leave=False):
        probs = torch.softmax(model(x.to(device, non_blocking=True)).float(), dim=1)
        conf, cell = probs.max(1)
        cells.append(cell.cpu().numpy())
        confs.append(conf.cpu().numpy())
    cells, confs = np.concatenate(cells), np.concatenate(confs)
    true = ds.coords.numpy()
    pred = centroids[cells]
    return pd.DataFrame({
        "id": ds.ids, "true_lat": true[:, 0], "true_lon": true[:, 1],
        "pred_lat": pred[:, 0], "pred_lon": pred[:, 1],
        "pred_cell": cells, "true_cell": ds.labels, "confidence": confs,
        "dist_km": haversine_np(pred[:, 0], pred[:, 1], true[:, 0], true[:, 1]),
    })


if __name__ == "__main__":
    main()
