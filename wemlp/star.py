"""Star network: three mooring lines pass messages to one platform node."""
import math

import torch
from torch import nn

GEOMETRY = [[1, 5, 9], [2, 6, 10], [3, 7, 11]]      # chain diameter, anchor radius, line length per line
HEADING, TENSION, POSE = [0, 4, 8], [12, 13, 14], [15, 16, 17]
FD_DEL, FD_MOTION = [18, 19, 20], [21, 22, 23, 24, 25, 26]
LINE_TARGETS = [6, 7, 8]


def mlp(sizes, dropout=0.0, norm=True):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.SiLU(), nn.Dropout(dropout)]
    layers.append(nn.Linear(*sizes[-2:]))
    return nn.Sequential(*layers, *([nn.LayerNorm(sizes[-1])] if norm else []))


def pool(mean, std, cols):
    """Common mean and std of columns that belong to interchangeable lines."""
    m = mean[cols].mean()
    return m, ((std[cols] ** 2 + mean[cols] ** 2).mean() - m ** 2).clamp_min(1e-12).sqrt()


class StarNet(nn.Module):
    """Predicts 12 targets from mooring features x (18, or 27 with frequency-domain prior) and globals g (12)."""

    def __init__(self, stats, hidden=48, dropout=0.1):
        super().__init__()
        self.fd = len(stats["x_mean"]) == 27
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float).clone())
        y_mean, y_std = self.y_mean.clone(), self.y_std.clone()
        y_mean[LINE_TARGETS], y_std[LINE_TARGETS] = pool(self.y_mean, self.y_std, LINE_TARGETS)
        self.register_buffer("out_mean", y_mean, persistent=False)
        self.register_buffer("out_std", y_std, persistent=False)
        d, fd = hidden, int(self.fd)
        self.platform_cols = POSE + FD_MOTION * fd
        self.global_encoder = mlp([12, d, d], dropout)
        self.line_encoder = mlp([8 + fd, d, d], dropout)
        self.platform_encoder = mlp([len(self.platform_cols), d, d], dropout)
        self.aggregate = mlp([2 * d, d], dropout)
        self.block = mlp([d, d, d], dropout)
        self.pose_head = mlp([d + 3, d, 3], dropout, norm=False)
        self.structure_head = mlp([d, 6], norm=False)
        self.line_head = mlp([2 * d + 5 + fd, d, 1], dropout, norm=False)

    def forward(self, x, g, noise=0.0):
        """Normalised predictions; `noise` perturbs the globals but not the wind direction relative to the lines."""
        heading = x[:, HEADING] * (math.pi / 180.0)
        diff = torch.atan2(g[:, 1], g[:, 2])[:, None] - heading
        wind = torch.stack([diff.cos(), diff.sin()], -1)
        lines = [wind, heading.sin()[..., None], heading.cos()[..., None]]
        for cols in GEOMETRY + [TENSION]:
            m, s = pool(self.x_mean, self.x_std, cols)
            lines.append(((x[:, cols] - m) / s)[..., None])
        fd = []
        if self.fd:
            fd = [((x[:, FD_DEL] - self.out_mean[LINE_TARGETS]) / self.out_std[LINE_TARGETS])[..., None]]
        z = self.global_encoder((g + noise - self.g_mean) / self.g_std)
        e = self.line_encoder(torch.cat(lines + fd, -1))
        z = z + (self.platform_encoder(((x - self.x_mean) / self.x_std)[:, self.platform_cols])
                 + self.aggregate(torch.cat([e.mean(1), e.max(1).values], -1)))
        z = z + self.block(z)
        prior = (x[:, POSE] - self.y_mean[9:]) / self.y_std[9:]
        pose = self.pose_head(torch.cat([z, prior], -1)) + prior * prior.new_tensor([1.0, 1.0, 0.0])
        shared = torch.cat([z, pose.detach()], -1)[:, None].expand(-1, 3, -1)
        line = self.line_head(torch.cat([shared, e, wind] + fd, -1))
        line = (line + fd[0] if fd else line).squeeze(-1)
        return torch.cat([self.structure_head(z), line, pose], -1)

    def predict(self, x, g):
        return self(x, g) * self.out_std + self.out_mean
