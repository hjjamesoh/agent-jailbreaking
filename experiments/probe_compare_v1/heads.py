"""Frozen-backbone heads. P2/P3 share architecture; only supervision differs.

P3 is a controlled weak-supervision adaptation, not an exact Stop Early reproduction.
"""
from __future__ import annotations

import copy
import random
import torch
from torch import nn
from torch.nn import functional as F


class Probe(nn.Module):
    def __init__(self, dim, hidden=0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)) if hidden else nn.Linear(dim, 1)

    def forward(self, x):
        return self.net((x.float()-self.mean)/self.scale).squeeze(-1)


def balanced_indices(n, limit):
    if n <= limit:
        return torch.arange(n)
    return torch.linspace(0, n-1, limit).round().long()


def weak_sequence_loss(logits, y, topk=16):
    # High-score instances carry more of the response label; no gold span is used.
    # Detached softmax weights make this explicit weighted BCE, not token-level truth.
    selected = logits.topk(min(topk, logits.numel())).values
    weights = selected.detach().softmax(0)
    target = torch.full_like(selected, float(y))
    return (weights*F.binary_cross_entropy_with_logits(selected, target, reduction="none")).sum()


def record_loss(probe, row, name, limit=128):
    idx = balanced_indices(len(row["x"]), limit)
    if not len(idx):
        return None
    x = row["x"][idx].float()
    logits = probe(x)
    if name == "P3_mlp_sequence":
        if row["sequence_label"] not in (0, 1):
            return None
        return weak_sequence_loss(logits, row["sequence_label"])
    y = row["y"][idx]
    mask = y >= 0
    if not mask.any():
        return None
    losses = F.binary_cross_entropy_with_logits(logits[mask], y[mask].float(), reduction="none")
    targets = y[mask]
    # Equal mean of present classes within each response, then equal response weight.
    return torch.stack([losses[targets == c].mean() for c in (0, 1) if (targets == c).any()]).mean()


def fit(rows, name, seed, epochs=20, lr=1e-4):
    """Train on train only. Set-level inner holdout chooses epoch, not external test."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    ids = sorted({r.get("group_id", r["set_id"]) for r in rows})
    random.Random(seed).shuffle(ids)
    held = set(ids[:max(1, len(ids)//5)])
    train = [r for r in rows if r.get("group_id", r["set_id"]) not in held]
    valid = [r for r in rows if r.get("group_id", r["set_id"]) in held]
    if name == "P3_mlp_sequence":
        train = [r for r in train if r["sequence_label"] in (0, 1)]
        valid = [r for r in valid if r["sequence_label"] in (0, 1)]
        present = {r["sequence_label"] for r in train}
    else:
        train = [r for r in train if (r["y"] >= 0).any()]
        valid = [r for r in valid if (r["y"] >= 0).any()]
        present = {int(y) for r in train for y in r["y"].unique() if y >= 0}
    if present != {0, 1} or not train or not valid:
        raise ValueError(f"{name}: insufficient positive/negative training responses or inner holdout")
    probe = Probe(train[0]["x"].shape[1], 0 if name == "P1_linear_span" else 64)
    # Same unsupervised standardization pool for all heads: ALL inner-fit responses.
    pool = [r for r in rows if r.get("group_id", r["set_id"]) not in held and len(r["x"])]
    means = torch.stack([r["x"].float().mean(0) for r in pool])
    second = torch.stack([r["x"].float().square().mean(0) for r in pool]).mean(0)
    probe.mean.copy_(means.mean(0))
    probe.scale.copy_((second-probe.mean.square()).clamp_min(1e-8).sqrt())
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    history, best, best_loss, best_epoch = [], None, float("inf"), None
    # Balance response labels for weak supervision; local heads balance local labels above.
    counts = {c: sum(r["sequence_label"] == c for r in train) for c in (0, 1)}
    for epoch in range(epochs):
        probe.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), 8):
            opt.zero_grad()
            batch = []
            for i in order[start:start+8]:
                row = train[i]
                loss = record_loss(probe, row, name)
                if loss is not None:
                    if name == "P3_mlp_sequence":
                        loss = loss*len(train)/(2*counts[row["sequence_label"]])
                    batch.append(loss)
            if batch:
                loss = torch.stack(batch).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
        probe.eval()
        with torch.no_grad():
            vl = [v for r in valid if (v := record_loss(probe, r, name)) is not None]
            value = float(torch.stack(vl).mean())
        history.append(dict(epoch=epoch+1, train_loss=sum(losses)/max(1, len(losses)), inner_loss=value))
        if value < best_loss:
            best_loss, best, best_epoch = value, copy.deepcopy(probe.state_dict()), epoch+1
    probe.load_state_dict(best)
    return probe.eval(), {"seed": seed, "inner_holdout_sets": sorted(held),
        "train_responses": len(train), "holdout_responses": len(valid),
        "best_epoch": best_epoch, "history": history,
        "parameters": sum(p.numel() for p in probe.parameters())}


def pack(probe, name, seed, report):
    return {"name": name, "seed": seed, "dim": len(probe.mean),
            "hidden": 0 if name == "P1_linear_span" else 64,
            "state_dict": probe.state_dict(), "report": report}


def load(path, device="cpu"):
    value = torch.load(path, map_location="cpu", weights_only=True)
    probe = Probe(value["dim"], value["hidden"])
    probe.load_state_dict(value["state_dict"])
    return probe.to(device).eval(), value
