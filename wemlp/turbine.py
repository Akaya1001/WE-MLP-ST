"""Rotor thrust, sea state and the 12 global input features."""
import math

import numpy as np

from . import CFG

T, SEA = CFG["turbine"], CFG["sea_states"]
AREA = math.pi * T["rotor_radius"] ** 2


def ct(ws):
    return float(np.interp(ws, T["ct_wind"], T["ct"]))


def thrust(ws):
    """Rotor thrust in N."""
    return 0.5 * T["air_density"] * AREA * ct(ws) * ws ** 2


def sea_state(ws, level=1):
    """(Hs, Tp) interpolated between the wind speeds of the table; level 0 low, 1 median, 2 high."""
    keys = sorted(SEA)
    w = min(max(float(ws), keys[0]), keys[-1])
    lo, hi = max(k for k in keys if k <= w), min(k for k in keys if k >= w)
    t = 0.0 if lo == hi else (w - lo) / (hi - lo)
    return tuple((1 - t) * a + t * b for a, b in zip(SEA[lo][level], SEA[hi][level]))


def median_sea(ws):
    return tuple(round(v, 3) for v in sea_state(ws))


def features(ws, wd, ti, hs=None, tp=None, gamma=0.0):
    """Global features for wind speed, direction [deg], turbulence intensity [%], sea state and yaw error [deg]."""
    if hs is None or tp is None:
        hs, tp = median_sea(ws)
    a = math.radians(wd)
    region = 1.0 / (1.0 + math.exp(-10.0 * (ws - T["rated_wind"])))
    return [ws, math.sin(a), math.cos(a), ti / 100.0, ws ** 3, region, ct(ws), thrust(ws), hs, tp, gamma, 0.0]
