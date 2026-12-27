"""Training loop for one fold. Works for any model in iris.models.MODELS.

The loop is finished. The TODOs mark the experiments worth trying once it runs.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from iris.config import TrainConfig
from iris.metrics import qwk


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def boundary_penalty(logits, label):
    """Probability the model puts on the wrong side of the GG1/GG2 boundary."""
    probs = torch.softmax(logits, dim=-1)[0]
    if label.item() == 1:
        return probs[2]
    if label.item() == 2:
        return probs[1]
    return probs.sum() * 0


def emd_loss(logits, label):
    """Squared earth mover's distance between the predicted grades and the true grade (Hou et al. 2017).

    ISUP is ordinal (0 < 1 < ... < 5); cross-entropy treats the grades as unrelated classes, so a
    benign slide called ISUP 5 costs it the same as one called ISUP 1. This loss compares the
    CUMULATIVE probabilities, P(grade <= k) for k = 0..4, with those of the true grade: all the
    probability on a grade d steps away costs d, so far-off grades cost more. 0 when perfect.
    logits: (batch, n_classes); label: (batch,).
    """
    probs = torch.softmax(logits, dim=-1)
    n = probs.shape[-1]
    cdf_pred = probs.cumsum(-1)[:, :-1]                                           # P(grade <= k), k = 0..n-2
    cdf_true = (torch.arange(n - 1, device=logits.device) >= label[:, None]).float()
    return ((cdf_pred - cdf_true) ** 2).sum(-1).mean()


def run_epoch(model, loader, loss_fn, optimizer=None, device="cpu", boundary_weight=0.0, emd_weight=0.0):
    train = optimizer is not None
    model.train(train)
    losses, y_true, y_pred = [], [], []
    for feats, label, _ in tqdm(loader, leave=False, desc="train" if train else "val"):
        feats, label = feats.squeeze(0).to(device), label.to(device)   # batch_size=1
        with torch.set_grad_enabled(train):
            out = model(feats)
            loss = loss_fn(out["logits"], label)
            if boundary_weight:
                loss = loss + boundary_weight * boundary_penalty(out["logits"], label)
            if emd_weight:
                loss = loss + emd_weight * emd_loss(out["logits"], label)
            
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
        y_true.append(label.item())
        y_pred.append(out["logits"].argmax(-1).item())
    return float(np.mean(losses)), qwk(y_true, y_pred), y_true, y_pred


def train_fold(model, train_ds, val_ds, cfg: TrainConfig, out_dir: Path, device="cpu"):
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    model.to(device)
    train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # ISUP is ORDINAL (0<1<...<5) but CrossEntropy treats it as 6 unrelated classes:
    # cfg.emd_weight adds an ordinal loss (emd_loss). Not tried yet: regression (1 output +
    # MSELoss, then thresholds), which most top PANDA solutions used.
    weight = None
    if cfg.class_weights:
        counts = np.bincount(train_ds.df.isup_grade, minlength=cfg.n_classes)
        present = counts > 0
        w = np.zeros(cfg.n_classes, dtype=np.float32)
        w[present] = counts.sum() / (present.sum() * counts[present])
        weight = torch.tensor(w, dtype=torch.float32)

    # With one slide per batch, reduction="mean" divides by weight[label] and cancels the class
    # weights completely (the 2026-11-13 run). reduction="sum" keeps them.
    loss_fn = nn.CrossEntropyLoss(
        weight=weight.to(device) if weight is not None else None,
        reduction="sum" if weight is not None else "mean",
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best, history = -1.0, []
    for epoch in range(cfg.epochs):
        tr_loss, tr_qwk, *_ = run_epoch(model, train_dl, loss_fn, optimizer, device, cfg.boundary_weight, cfg.emd_weight)
        va_loss, va_qwk, yt, yp = run_epoch(model, val_dl, loss_fn, None, device, cfg.boundary_weight, cfg.emd_weight)
        scheduler.step()
        history.append(dict(epoch=epoch, tr_loss=tr_loss, tr_qwk=tr_qwk, va_loss=va_loss, va_qwk=va_qwk))
        print(f"ep {epoch:02d} | train loss {tr_loss:.3f} qwk {tr_qwk:.3f} | val loss {va_loss:.3f} qwk {va_qwk:.3f}")
        if va_qwk > best:
            best = va_qwk
            torch.save(model.state_dict(), out_dir / "best.pt")
            with open(out_dir / "val_preds.json", "w") as f:
                json.dump({"y_true": yt, "y_pred": yp}, f)
        # TODO: early stopping (stop if val QWK hasn't improved for ~8 epochs)

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=1)
    return best
