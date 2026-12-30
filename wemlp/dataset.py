"""OpenFAST results to the 12 targets and the training table."""
import struct
from pathlib import Path

import fatpack
import numpy as np

from . import CFG
from .mooring import features as node_features
from .turbine import features as global_features

L = CFG["labels"]


def read_outb(path, start=L["start"]):
    """Channels of an OpenFAST binary file (FileID 4) from `start` [s] on, and the time step."""
    raw = Path(path).read_bytes()
    kind, width, n, steps, t0, dt = struct.unpack_from("<hhiidd", raw)
    if kind != 4:
        raise ValueError(f"{path}: FileID {kind}, expected 4")
    scale, offset = np.frombuffer(raw, "<f4", 2 * n, 28).reshape(2, n).astype(float)
    p = 28 + 8 * n
    p += 4 + struct.unpack_from("<i", raw, p)[0]
    names = [raw[p + i * width:p + (i + 1) * width].decode("latin-1").strip() for i in range(1, n + 1)]
    data = np.frombuffer(raw, "<i2", n * steps, p + 2 * width * (n + 1)).reshape(steps, n)
    data = data[t0 + np.arange(steps) * dt >= start]
    return {names[i]: (data[:, i] - offset[i]) / scale[i] for i in reversed(range(n))}, dt


def damage_equivalent_load(signal, dt, m):
    """Rainflow damage-equivalent range at 1 Hz for the S-N exponent m."""
    ranges = fatpack.find_rainflow_ranges(signal, k=L["rainflow_classes"])
    return (np.sum(ranges ** m) / (len(signal) * dt)) ** (1.0 / m) if len(ranges) else 0.0


def targets(ch, dt):
    """Mean power [kW], eight DELs [kNm, lines kN] and mean surge, sway [m], yaw [deg]; None for unusable runs."""
    if len(ch["GenPwr"]) * dt < L["min_duration"] or (ch["RotSpeed"] < 0).any():
        return None
    dels = [damage_equivalent_load(ch[c], dt, m) * (1e-3 if c.startswith("FAIR") else 1.0) for c, m in L["exponents"].items()]
    y = np.array([ch["GenPwr"].mean(), *dels, *(ch[c].mean() for c in ("PtfmSurge", "PtfmSway", "PtfmYaw"))], np.float32)
    return None if np.isnan(y).any() else y


def build(cases, results, out, turbine=None):
    """Write the training table for all cases with a result file <results>/<name>.outb.

    A `wemlp.raft.Turbine` appends the nine frequency-domain columns."""
    table = {k: [] for k in ("x", "g", "y", "name", "split", "relocated")}
    for c in cases:
        path = Path(results) / f"{c['name']}.outb"
        y = targets(*read_outb(path)) if path.is_file() else None
        x = node_features(c["rows"], [(c["ws"], c["wd"])])[0]
        if y is None or np.isnan(x).any():
            continue
        g = np.array(global_features(c["ws"], c["wd"], c["ti"], c["hs"], c["tp"], c["yaw"]))
        if turbine:
            x = np.r_[x, turbine.features(x[:12], g)]
        for k, v in zip(table, (x, g, y, c["name"], c["split"], c["group"] in ("relocation", "extended"))):
            table[k].append(v)
    np.savez_compressed(out, **{k: np.array(v) for k, v in table.items()})
