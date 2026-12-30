"""Mooring designs: MoorDyn file, line features and static equilibrium."""
import contextlib
import io
import math
import tempfile
from pathlib import Path

import numpy as np

from . import CFG
from .turbine import thrust

M, BASE, MD = CFG["mooring"], CFG["mooring"]["base"], CFG["mooring"]["moordyn"]
DROP = M["water_depth"] - M["fairlead_depth"]


def line_length(radius, beta):
    """Unstretched length between the taut (beta = 0) and the fully slack line (beta = 1)."""
    span = radius - M["fairlead_radius"]
    taut = math.sqrt(DROP * DROP + span * span)
    return taut + beta * (DROP + span - taut)


def slack_factor(radius, length):
    span = radius - M["fairlead_radius"]
    taut = math.sqrt(DROP * DROP + span * span)
    return (length - taut) / (DROP + span - taut)


def lines(design):
    """MoorDyn rows of a design: three tuples (heading deg, anchor radius m, nominal diameter m, slack factor)."""
    out = []
    for heading, radius, d, beta in design:
        c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        out.append(dict(anchor=(f"{radius * c:.2f}", f"{radius * s:.2f}"),
                        fairlead=(f"{M['fairlead_radius'] * c:.2f}", f"{M['fairlead_radius'] * s:.2f}"),
                        diameter=f"{M['diameter_factor'] * d:.4f}", mass=f"{M['mass_factor'] * d ** 2:.2f}",
                        stiffness=f"{M['stiffness_factor'] * d ** 2:.3e}", length=f"{line_length(radius, beta):.3f}"))
    return out


def scaled_base(f_length=1.0, f_radius=1.0, f_mass=1.0, headings=None):
    """MoorDyn rows of the base mooring with scaled length, anchor radius and mass, or with other headings."""
    out = []
    for i, (anchor, fairlead) in enumerate(zip(BASE["anchors"], BASE["fairleads"])):
        if headings is None:
            anchor = (anchor[0] * f_radius, anchor[1] * f_radius)
        else:
            c, s = math.cos(math.radians(headings[i])), math.sin(math.radians(headings[i]))
            r, rf = math.hypot(*anchor) * f_radius, math.hypot(*fairlead)
            anchor, fairlead = (r * c, r * s), (rf * c, rf * s)
        out.append(dict(anchor=tuple(f"{v:.2f}" for v in anchor), fairlead=tuple(f"{v:.2f}" for v in fairlead),
                        diameter=f"{BASE['diameter'] * math.sqrt(f_mass):.4f}", mass=f"{BASE['mass'] * f_mass:.2f}",
                        stiffness=f"{BASE['stiffness'] * f_mass:.4e}", length=f"{BASE['length'] * f_length:.3f}"))
    return out


def moordyn_text(rows, segments=M["segments"]):
    """Complete MoorDyn v2 input file."""
    segments = [segments] * len(rows) if isinstance(segments, int) else segments
    text = ["MoorDyn v2 Input File", "--- LINE TYPES ---", "TypeName Diam Mass/m EA BA/-zeta EI Cd Ca CdAx CaAx",
            "(name) (m) (kg/m) (N) (N-s/-) (N-m^2) (-) (-) (-) (-)"]
    text += [f"Chain{i} {r['diameter']} {r['mass']} {r['stiffness']} {MD['damping']:.3e} 0.000e+00 "
             f"{MD['cd']} {MD['ca']} {MD['cd_axial']} {MD['ca_axial']}" for i, r in enumerate(rows, 1)]
    text += ["--- POINTS ---", "ID Attachment X Y Z Mass Volume CdA Ca", "(-) (-) (m) (m) (m) (kg) (m3) (m^2) (-)"]
    for i, r in enumerate(rows):
        text += [f"{2 * i + 1} Fixed {' '.join(r['anchor'])} {-M['water_depth']:.2f} 0 0 0 0",
                 f"{2 * i + 2} Vessel {' '.join(r['fairlead'])} {-M['fairlead_depth']:.2f} 0 0 0 0"]
    text += ["--- LINES ---", "ID LineType AttachA AttachB UnstrLen NumSegs LineOutputs", "(-) (name) (-) (-) (m) (-) (-)"]
    text += [f"{i} Chain{i} {2 * i - 1} {2 * i} {r['length']} {n} -" for i, (r, n) in enumerate(zip(rows, segments), 1)]
    text += ["--- OPTIONS ---"] + [f"{MD[k]} {k}" for k in ("dtM", "kb", "cb", "TmaxIC")]
    text += ["9999.0 dtout", f"{MD['g']} g", f"{M['water_depth']} depth", f"{MD['rho']} rho", "--- OUTPUTS ---"]
    return "\n".join(text + [f"{a}Ten{i}" for a in ("Fair", "Anch") for i in range(1, len(rows) + 1)] + ["END", "--- end ---", ""])


def segments(rows, offset=(0.0, 0.0), drops=(DROP,) * 3):
    """Number of MoorDyn segments per line, 38 to 42, that puts the touchdown point farthest from a node.

    offset: horizontal position of the platform [m], drops: height of the fairleads above the seabed [m]."""
    from moorpy.Catenary import catenary
    out = []
    for r, drop in zip(rows, drops):
        length, d = float(r["length"]), float(r["diameter"])
        weight = (float(r["mass"]) - MD["rho"] * math.pi * d ** 2 / 4) * MD["g"]
        span = math.hypot(*(float(f) + o - float(a) for f, o, a in zip(r["fairlead"], offset, r["anchor"])))
        bed = catenary(span, drop, length, float(r["stiffness"]), weight, CB=0.0)[4]["LBot"]
        gap = {n: abs(length - bed - min(max(round((length - bed) / (length / n)), 1), n - 1) * (length / n)) for n in M["segment_choice"]}
        out.append(max(gap, key=gap.get) if bed > 1e-6 else M["segments"])
    return out


def geometry(rows):
    """12 features: per line heading [deg, compass], diameter [m], anchor radius and length over water depth."""
    out = []
    for r in rows:
        x, y = map(float, r["anchor"])
        out += [math.degrees(math.atan2(x, y)) % 360, float(r["diameter"]),
                math.sqrt(x ** 2 + y ** 2) / M["water_depth"], float(r["length"]) / M["water_depth"]]
    return np.array(out, dtype=np.float32)


def system(path):
    """MoorPy system with the platform as a body that can only drift and yaw."""
    import moorpy
    ms = moorpy.System(file=str(path), depth=M["water_depth"])
    body = ms.addBody(0, np.zeros(6), AWP=M["static"]["waterplane_area"], rM=np.array([0.0, 0.0, M["static"]["metacentre"]]))
    for p in ms.pointList:
        if p.type == -1:
            body.attachPoint(p.number, p.r)
            p.type = 1
    ms.initialize()
    return ms


@contextlib.contextmanager
def moordyn_file(rows):
    """Temporary MoorDyn file; also silences MoorPy."""
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        path = Path(folder) / "mooring.dat"
        path.write_text(moordyn_text(rows))
        yield path


def equilibrium(path, force, attempts=((1, False),)):
    """Static solution under a horizontal force (Fx, Fy) in N; attempts: load steps and finite-difference stiffness."""
    for i, (steps, finite) in enumerate(attempts, 1):
        ms = system(path)
        try:
            for step in range(1, steps + 1):
                ms.bodyList[0].f6Ext = step / steps * np.array([*force, 0.0, 0.0, 0.0, 0.0])
                ms.solveEquilibrium3(DOFtype="free", finite_difference=finite)
            return ms
        except Exception:                                # MoorPy raises its own SolveError
            if i == len(attempts):
                raise


def state(ms):
    """Fairlead tensions [MN] of the three lines, surge and sway [m], yaw [deg]."""
    r = ms.bodyList[0].r6
    return *(float(ln.TB) / 1e6 for ln in ms.lineList), float(r[0]), float(r[1]), math.degrees(r[5])


def static_state(path, ws, wd):
    """State under the thrust at wind speed ws and direction wd; NaN if MoorPy does not converge."""
    a, t = math.radians(-wd), thrust(ws)
    try:
        return state(equilibrium(path, (t * math.cos(a), t * math.sin(a))))
    except Exception:
        return (math.nan,) * 6


def features(rows, weather):
    """18 node features per (ws, wd) in `weather`: line geometry and static state."""
    geo = geometry(rows)
    with moordyn_file(rows) as path:
        return np.array([np.r_[geo, static_state(path, ws, wd)] for ws, wd in weather])
