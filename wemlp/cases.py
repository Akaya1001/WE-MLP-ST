"""The single-turbine training and validation cases."""
import math
import random
import zlib

from . import CFG
from .mooring import BASE, DROP, M, lines, moordyn_file, scaled_base, static_state
from .turbine import SEA, median_sea, sea_state

C = CFG["cases"]


def seed(*key):
    return zlib.crc32("|".join(map(str, key)).encode()) % 2147483646 + 1


def wrap(angle):
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def nearest(table, ws):
    return table[min(table, key=lambda k: abs(k - ws))]


def case(group, ws, wd, ti=12, sea=(2.0, 6.0), yaw=0.0, rows=None, val=False, width=270, wind=1, wave=0, own_field=False,
         start_static=False):
    """One simulation. `own_field` gives every turbulence level its own wind field; angles in deg, `ti` in %."""
    ws, wd, ti = float(ws), float(wd), float(nearest(C["site_ti"], ws) if ti is None else ti)
    key = (ws, wind, ti) if own_field else (ws, wind)
    waves = [seed(f"wave{i}", ws, wd, *map(float, sea), wave) for i in (1, 2)] if wave else C["wave_seeds"]
    return dict(group=group, ws=ws, wd=wd, ti=ti, hs=float(sea[0]), tp=float(sea[1]), yaw=float(yaw),
                rows=rows or scaled_base(), split="val" if val else "train", width=width,
                field=f"ws{ws:g}_ti{ti:g}_s{wind}_w{width}", wind_seeds=[seed(f"wind{i}", *key) for i in (1, 2)],
                wave_seeds=waves, start_static=start_static)


def held_out(ws):
    return ws in C["validation_wind_speeds"]


def grid():
    directions = [22.5 * i for i in range(-8, 8) if 22.5 * i not in C["held_out_directions"]]
    out = [case("grid", ws, wd, ti, val=held_out(ws)) for ws in C["wind_speeds"] for wd in directions for ti in C["ti"]]
    return out + [case("grid", ws, 180, ti, val=held_out(ws)) for ws in (6, 10, 14) for ti in (6, 12, 18)]


def sea_and_yaw():
    out = []
    for ws, states in SEA.items():
        hs, tp = states[1]
        out += [case("sea", ws, wd, sea=s) for s in states + [[hs, tp + 3.0]] for wd in (0, 45, 90, 135, 180, -45, -90, -135)]
    out += [case("sea", ws, wd, sea=nearest(SEA, ws)[1]) for ws, wd in ((12, 0), (12, 60), (12, 180), (18, 60))]
    yaws = [y for y in range(-25, 26, 5) if y and y not in C["held_out_yaw"]]
    out += [case("yaw", ws, wd, None, yaw=y) for ws in (5, 7, 9, 11, 13) for wd in (0, 90, 180, -90) for y in yaws]
    return out + [case("yaw", ws, wd, None, yaw=y) for ws in (6, 12) for wd in (0, 90) for y in (20, -10)]


def strata(rng, n):
    s = [(i + rng.random()) / n for i in range(n)]
    rng.shuffle(s)
    return s


def random_weather(rng, n, levels):
    """Stratified draws of wind direction, sea state and yaw error over the given (wind speed, TI) levels."""
    levels = (levels * (n // len(levels) + 1))[:n]
    rng.shuffle(levels)
    out = []
    for (ws, ti), a, b, c, d in zip(levels, *(strata(rng, n) for _ in range(4))):
        (h0, t0), (h1, t1) = sea_state(ws, 0), sea_state(ws, 2)
        tp = max(t0 + (t1 - t0) * b + (-0.75 + 3.75 * c), 4.0)
        out.append(dict(ws=ws, wd=wrap(round((-180.0 + 360.0 * a) * 2) / 2), ti=ti,
                        sea=(round((h0 + (h1 - h0) * b) * 20) / 20, round(tp * 10) / 10),
                        yaw=round((2 * d - 1) * C["random_weather"]["yaw_max"] * 2) / 2))
    return out


def allowed(w):
    return w["yaw"] not in C["held_out_yaw"] and w["wd"] not in C["held_out_directions"]


def weather_and_scaled_mooring():
    levels = [(ws, ti) for ws in C["wind_speeds"] for ti in C["ti"]]
    r, s = C["random_weather"], C["scaled_mooring"]
    out = [case("weather", **w) for w in random_weather(random.Random(r["seed"]), r["n"], levels) if allowed(w)]
    rng = random.Random(s["seed"])
    weather = random_weather(rng, s["n"], levels)
    for w, *q in zip(weather, *(strata(rng, s["n"]) for _ in range(3))):
        length, radius, mass = (lo + (hi - lo) * v for v, (lo, hi) in zip(q, (s["length"], s["radius"], s["mass"])))
        chord = math.hypot(BASE["radius"] * radius - M["fairlead_radius"], DROP)
        length = max(length, s["min_slack"] * chord / BASE["length"])
        if allowed(w):
            out.append(case("scaled", **w, rows=scaled_base(round(length, 3), round(radius, 3), round(mass, 2))))
    return out + [case("scaled", ws, wd, ti, (hs, tp), yaw, scaled_base(fl, fr))
                  for ws, wd, ti, hs, tp, yaw, fl, fr in s["single"]]


def gaps(h):
    return h[1] - h[0], h[2] - h[1], 360.0 - h[2] + h[0]


def draw_headings(rng):
    """Three headings on a 5 deg grid that respect the smallest and largest gap."""
    r = C["relocation"]
    while True:
        h = sorted(round(rng.uniform(0, 360) / 5.0) * 5.0 % 360 for _ in range(3))
        if min(gaps(h)) >= r["min_gap"] and max(gaps(h)) <= r["max_gap"]:
            return h


def draw_design(rng, space):
    h = draw_headings(rng)
    rng.shuffle(h)
    return [(x, round(rng.uniform(*C["relocation"]["radius"]), 1), round(rng.uniform(*space["diameter"]), 4),
             round(rng.uniform(*space["slack"]), 3)) for x in h]


def chain_and_headings():
    m, h, width = C["chain_mass"], C["headings"], C["relocation"]["box_width"]
    out = [case("chain", ws, wd, rows=scaled_base(f_mass=f), val=held_out(ws))
           for f in m["factors"] for ws in m["wind_speeds"] for wd in m["directions"]]
    out += [case("asymmetric", ws, 0, None, rows=scaled_base(headings=h["asymmetric"]), val=held_out(ws))
            for ws in C["wind_speeds"]]
    rng, seen = random.Random(h["seed"]), []
    while len(seen) < h["n"]:
        t = draw_headings(rng)
        if t not in seen:
            seen.append(t)
    return out + [case("headings", ws, wd, sea=nearest(SEA, ws)[1], rows=scaled_base(headings=t), width=width)
                  for t in seen for ws in h["wind_speeds"] for wd in h["directions"]]


def relocation():
    r, out = C["relocation"], []
    for s, first in zip(r["seeds"], r["first_id"]):
        rng = random.Random(s)
        for i, w in enumerate(random_weather(rng, r["n"], [(ws, 12) for ws in r["wind_speeds"]])):
            rows = lines(draw_design(rng, r))
            if allowed(w):
                out.append(case("relocation", **w, rows=rows, val=(first + i) % 10 == 7, width=r["box_width"]))
    return out


def extended_designs(k):
    """Designs of draw k that hold their position in all 40 wind cells, with the cells of excessive static yaw."""
    e, out = C["extended"], []
    rng = random.Random(e["seeds"][k])
    while len(out) < e["n"]:
        rows = lines(draw_design(rng, e))
        with moordyn_file(rows) as path:
            state = {(j, i): static_state(path, ws, wd) for j, ws in enumerate(e["wind_speeds"])
                     for i, wd in enumerate(C["sector_directions"])}
        across = [abs(s[3] * math.sin(math.radians(C["sector_directions"][i])) + s[4] * math.cos(
            math.radians(C["sector_directions"][i]))) for (_, i), s in state.items()]
        if all(a <= e["max_offset"] for a in across):    # False for NaN
            out.append((rows, {cell for cell, s in state.items() if abs(s[5]) > e["max_yaw"]}))
    return out


def ten_cells(i, blocked):
    """Per wind speed one even and one odd sector, rotating with the design index i and avoiding blocked cells."""
    out = []
    for j in range(5):
        used = set()
        for start in (2 * ((i + j) % 4), 2 * ((i // 4 + 3 * j) % 4) + 1):
            order = [(start + 2 * m) % 8 for m in range(4)]
            k = next((k for k in order + [(k + 1) % 8 for k in order] if (j, k) not in blocked and k not in used), None)
            if k is not None:
                used.add(k)
                out.append((j, k))
    return out


def extended():
    e, out = C["extended"], []
    for block in (0, 1):
        for i, (rows, blocked) in enumerate(extended_designs(block)):
            cells = [(j, k) for j in range(5) for k in range(8)] if block == 0 else ten_cells(i, blocked)
            for j, k in cells:
                ws = e["wind_speeds"][j]
                out += [case("extended", ws, C["sector_directions"][k], ti, median_sea(ws), rows=rows, width=960,
                             val=(e["first_id"][block] + i) % 10 == 7, wind=e["wind_seeds"][block] + k % 2,
                             wave=e["wave_seeds"][block] + k % 4, own_field=True, start_static=True)
                        for ti in (e["ti"][:1] if block == 0 else e["ti"][1:])]
    return out


def plan(with_extended=True):
    """All cases with running names; the last group solves about 6,000 static equilibria (minutes)."""
    out = grid() + sea_and_yaw() + weather_and_scaled_mooring() + chain_and_headings() + relocation()
    out += extended() if with_extended else []
    for i, c in enumerate(out):
        c["name"] = f"{c['group']}_{i:05d}"
    return out
