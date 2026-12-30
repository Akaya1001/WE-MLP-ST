"""Ensemble prediction with the trained star networks."""
from pathlib import Path

import numpy as np
import torch

from .star import StarNet

WEIGHTS = Path(__file__).parent / "weights"


def load(path):
    """Restore one network from a checkpoint written by `wemlp.train`."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = StarNet({k: v for k, v in state.items() if k.endswith(("_mean", "_std"))})
    net.load_state_dict(state)
    return net.eval()


class Ensemble:
    """Mean of the five networks in `folder`, by default the shipped ones for 18 or 27 input features."""

    def __init__(self, name="d20b_stern", folder=WEIGHTS):
        self.nets = [load(p) for p in sorted((Path(folder) / name).glob("*.pt"))]
        if not self.nets:
            raise FileNotFoundError(f"no weights in {Path(folder) / name}")

    @torch.no_grad()
    def members(self, x, g):
        """Predictions per network, shape (networks, cases, 12)."""
        x, g = (torch.tensor(np.asarray(a), dtype=torch.float) for a in (x, g))
        return np.stack([net.predict(x, g).double().numpy() for net in self.nets])

    def __call__(self, x, g):
        return self.members(x, g).mean(0)
