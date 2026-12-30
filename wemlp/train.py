"""Train the star-network ensemble on a table from `wemlp.dataset` (npz with x, g, y, split, relocated)."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import CFG
from .star import StarNet


class Cases(Dataset):
    """Training cases with fresh relative noise for the globals on every access."""

    def __init__(self, x, g, y, noise):
        self.x, self.g, self.y, self.noise = x, g, y, noise

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        g = self.g[i]
        return self.x[i], g, self.y[i], torch.randn_like(g) * self.noise * g.abs()


def sampling_weights(hit, share):
    """Draw weights so that the cases marked in `hit` make up `share` of every epoch."""
    if hit.all() or not hit.any():
        return torch.ones(len(hit), dtype=torch.double) / len(hit)
    return torch.tensor(np.where(hit, share / hit.sum(), (1 - share) / (~hit).sum()))


def statistics(x, g, y, w):
    """Weighted mean and std of all columns; constant columns get std 1."""
    out = {}
    for key, v in (("x", x), ("g", g), ("y", y)):
        d = v.double()
        mean = (w[:, None] * d).sum(0)
        std = ((w[:, None] * d ** 2).sum(0) - mean ** 2).clamp(min=0).sqrt().float()
        const = (v == v[0]).all(0)
        out[key + "_mean"] = torch.where(const, v[0], mean.float())
        out[key + "_std"] = torch.where(const | (std < 1e-6), torch.ones_like(std), std)
    return out


def loss(pred, target, weights):
    err = (pred - target) ** 2
    return (weights * err[:, :9]).mean() + err[:, 9:].mean()


def fit(table, seed, path, cfg=CFG["training"], log=print):
    """Train one network and save the state with the lowest validation loss to `path`."""
    torch.manual_seed(seed)
    split = np.asarray(table["split"])
    part = {s: [torch.as_tensor(table[k][split == s], dtype=torch.float) for k in "xgy"] for s in ("train", "val")}
    w = sampling_weights(table["relocated"][split == "train"], cfg["relocated_share"])
    stats = statistics(*part["train"], w / w.sum())
    net = StarNet(stats, cfg["hidden"], cfg["dropout"])
    loader = DataLoader(Cases(*part["train"], cfg["global_noise"]), cfg["batch"],
                        sampler=WeightedRandomSampler(w, len(w), replacement=True))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    weights = torch.tensor(cfg["target_weights"])

    def error(x, g, y, noise=0.0):
        return loss(net(x, g, noise), (y - net.out_mean) / net.out_std, weights)

    best, history = np.inf, []
    for epoch in range(cfg["epochs"]):
        net.train()
        for batch in loader:
            opt.zero_grad()
            error(*batch).backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            history.append(error(*part["val"]).item())
        if history[-1] < best:
            best = history[-1]
            torch.save(net.state_dict(), path)
        log(f"seed {seed} epoch {epoch + 1} validation loss {history[-1]:.6f}")
    return history


def train(table, folder, cfg=CFG["training"]):
    """Train one network per seed into `folder`."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    data = dict(np.load(table))
    return [fit(data, seed, Path(folder) / f"s{seed:03d}.pt", cfg) for seed in cfg["seeds"]]
