"""Training loop with class-weighted BCE, AdamW and early stopping.

``train.monitor`` selects the early-stopping criterion on the validation split:
``auc`` (default) or ``loss`` (validation BCE, smoother on small validation sets).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from alzprog.data.dataset import Arrays, FeatureLayout, iterate_batches, to_torch
from alzprog.models.model import MultimodalLongitudinalNet


@dataclass
class TrainResult:
    model: MultimodalLongitudinalNet
    best_epoch: int
    best_val_auc: float
    history: list[dict] = field(default_factory=list)


@torch.no_grad()
def predict_proba(model: nn.Module, arr: Arrays, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(b)).numpy() for b in iterate_batches(arr, batch_size, shuffle=False)]
    return np.concatenate(out) if out else np.zeros(0)


def train_model(
    train: Arrays, val: Arrays, layout: FeatureLayout, model_cfg: dict, train_cfg: dict, seed: int = 0
) -> TrainResult:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MultimodalLongitudinalNet.from_config(layout, model_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    n_pos = float(train["y"].sum())
    pos_weight = torch.tensor((len(train["y"]) - n_pos) / max(n_pos, 1.0))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_t = to_torch(val)

    monitor = train_cfg.get("monitor", "auc")
    if monitor not in {"auc", "loss"}:
        raise ValueError(f"train.monitor must be 'auc' or 'loss', got {monitor!r}")
    best = {"score": -np.inf, "auc": float("nan"), "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    history, bad = [], 0
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in iterate_batches(train, train_cfg["batch_size"], shuffle=True, rng=rng):
            opt.zero_grad()
            loss = loss_fn(model(batch), batch["y"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch["y"])
        model.eval()
        with torch.no_grad():
            logits = model(val_t)
            val_loss = loss_fn(logits, val_t["y"]).item()
        p_val = torch.sigmoid(logits).numpy()
        val_auc = roc_auc_score(val["y"], p_val) if len(np.unique(val["y"])) == 2 else 0.5
        history.append({"epoch": epoch, "train_loss": total / len(train["y"]), "val_loss": val_loss, "val_auc": val_auc})
        score = val_auc if monitor == "auc" else -val_loss
        if score > best["score"] + 1e-4:
            best = {"score": score, "auc": val_auc, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= train_cfg["patience"]:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return TrainResult(model, best["epoch"], float(best["auc"]), history)
