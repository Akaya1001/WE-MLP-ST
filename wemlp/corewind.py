"""Public COREWIND OpenFAST model of the Activefloat: file access and platform hydrodynamics in the global frame."""
import math
import os
import re
from pathlib import Path

import numpy as np

from . import CFG

H = CFG["hydrodynamics"]
NAME = "Activefloat_IEA-15-240-RWT"


def folder():
    """Folder OpenFASTModel_v1 of the COREWIND download, set by the environment variable WEMLP_MODEL."""
    if "WEMLP_MODEL" not in os.environ:
        raise SystemExit("Set WEMLP_MODEL to the folder OpenFASTModel_v1 of the COREWIND model")
    return Path(os.environ["WEMLP_MODEL"])


def read(name):
    return (folder() / name).read_text(errors="replace")


def value(text, key):
    """First number of the input line that defines `key`."""
    return float(re.search(rf"^\s*(\S+)\s+{re.escape(key)}(?=\s)", text, re.M).group(1))


def table(text, marker, skip, n=None, columns=None):
    """Numeric rows from `skip` lines below the first line with `marker`; n: number, its key, or None for the next line."""
    lines = text.splitlines()
    i = next(k for k, s in enumerate(lines) if marker in s)
    n = int(lines[i + 1].split()[0]) if n is None else int(value(text, n)) if isinstance(n, str) else n
    return np.array([[float(v) for v in s.split()[:columns]] for s in lines[i + skip:i + skip + n]])


def rotate(v):
    """Turn (Fx, Fy, Fz, Mx, My, Mz) on the last axis by +90 deg: platform files to the global frame."""
    return v[..., [1, 0, 2, 4, 3, 5]] * np.array([-1, 1, 1, -1, 1, 1])


def body_heading(beta):
    return beta - 90.0 if beta >= -90.0 else beta + 270.0


def tag(beta):
    return "00" if beta == 0 else f"m{-beta:.0f}" if beta < 0 else f"{beta:.0f}"


def wamit_1(path):
    """Added mass and damping: periods and matrices (n, 2, 6, 6); period -1 is the static, 0 the infinite-frequency limit."""
    out = {}
    for t, i, j, *ab in (map(float, s.split()) for s in path.read_text().splitlines() if s.strip()):
        out.setdefault(t, np.zeros((2, 6, 6)))[:len(ab), int(i) - 1, int(j) - 1] = ab
    return np.array(list(out)), np.array(list(out.values()))


def wamit_3(path):
    """Wave excitation: periods, headings and complex loads (periods, headings, 6)."""
    d = np.loadtxt(path)
    periods, headings = d[np.sort(np.unique(d[:, 0], return_index=True)[1]), 0], np.unique(d[:, 1])
    out = np.zeros((len(periods), len(headings), 6), complex)
    p = np.argmax(d[:, :1] == periods, axis=1)
    out[p, np.searchsorted(headings, d[:, 1]), d[:, 2].astype(int) - 1] = d[:, 5] + 1j * d[:, 6]
    return periods, headings, out


def hydrostatics(path):
    c = np.zeros((6, 6))
    for i, j, v in np.loadtxt(path):
        c[int(i) - 1, int(j) - 1] = v
    return c


def difference_qtf(path):
    """AQWA record to headings, periods and difference-frequency loads (headings, n, n, 6) about the still-water origin."""
    t = path.read_text().split()
    nh, nf = int(t[3]), int(t[4])
    v = np.array(t[5:], float)
    d = v[nh + nf:].reshape(-1, 28)
    q = np.zeros((nh, nf, nf, 6), complex)
    q[tuple(d[:, 1:4].astype(int).T - 1)] = d[:, 4:10] + 1j * d[:, 10:16]
    q[..., 3] -= H["qtf_reference"] * q[..., 1]
    q[..., 4] += H["qtf_reference"] * q[..., 0]
    return v[:nh].round(3), 2 * math.pi / v[nh:nh + nf], q / (H["density"] * H["gravity"])


def loads(prefix, f):
    """WAMIT lines with modulus, phase, real and imaginary part of the six load components."""
    return [f"{prefix}\t{i}\t{abs(v):.6e}\t{math.degrees(math.atan2(v.imag, v.real)):.6e}\t{v.real:.6e}\t{v.imag:.6e}"
            for i, v in enumerate(f, 1)]


def write_hydro_data(target):
    """Write the hydrodynamic data for all wave headings in the global frame, one file set per heading."""
    source, target = folder() / "HydroData", Path(target)
    target.mkdir(parents=True, exist_ok=True)
    periods, ab = wamit_1(source / "Activefloat.1")
    ab = rotate(np.swapaxes(rotate(np.swapaxes(ab, -1, -2)), -1, -2))
    first = [f"{t:.6e}\t{i + 1}\t{j + 1}\t{a[0, i, j]:.6e}" + (f"\t{a[1, i, j]:.6e}" if t > 0 else "")
             for t, a in zip(periods, ab) for i in range(6) for j in range(6)]
    c = hydrostatics(source / "Activefloat.hst")
    c = rotate(rotate(c.T).T)
    static = [f"{i + 1}\t{j + 1}\t{c[i, j]:.6e}" for i in range(6) for j in range(6)]
    t3, headings, x = wamit_3(source / "Activefloat.3")
    where = {b: k for k, b in enumerate(headings)}
    third = [s for k, t in enumerate(t3) for b in headings
             for s in loads(f"{t:.6e}\t{b:.6e}", rotate(x[k, where[body_heading(b)]]))]
    betas, t2, q = difference_qtf(source / "ANALYSIS.QTF")
    where = {b: k for k, b in enumerate(betas)}
    for b in betas:
        f = rotate(q[where[body_heading(b)]])
        second = [s for i, p in enumerate(t2) for j, r in enumerate(t2) for s in loads(f"{p:.6e}\t{r:.6e}\t{b:.4f}\t{b:.4f}", f[i, j])]
        for suffix, text in ((".1", first), (".3", third), (".hst", static), (".12d", ["WAMIT difference-frequency QTF", *second])):
            (target / f"Activefloat_{tag(b)}{suffix}").write_text("\n".join(text) + "\n")


def hydro_data():
    """Folder with the platform data in the global frame, written next to the COREWIND files on first use."""
    target = folder() / "HydroData_global"
    if not (target / f"Activefloat_{tag(-165.0)}.12d").is_file():
        write_hydro_data(target)
    return target
