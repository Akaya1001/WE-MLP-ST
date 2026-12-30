"""Frequency-domain model of one moored turbine: line tension spectra, fatigue loads and platform motions.

Extends RAFT 2.0.4 by rotor wind excitation, a nodal line model with seabed contact and the WAMIT data of the platform."""
import contextlib
import functools
import io
import math
import os

os.environ.setdefault("PYTHONBREAKPOINT", "0")           # RAFT stops in a breakpoint() on one error path

import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg import solve_banded

from . import CFG, corewind as cw
from .mooring import M, MD, geometry, scaled_base
from .openfast import controller

R, T = CFG["raft"], CFG["turbine"]
RHO, G = R["water_density"], R["gravity"]


def quiet(f, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kw)


# Fatigue of a tension spectrum

def dirlik_del(f, psd, m=3.0):
    """Damage-equivalent range at 1 Hz of a one-sided spectrum over the uniform frequency grid f (Dirlik 1985)."""
    df = f[1] - f[0]
    m0, m1, m2, m4 = (float((f ** k * psd).sum() * df) for k in (0, 1, 2, 4))
    if min(m0, m2, m4) <= 0.0:
        return 0.0
    gam, xm = min(m2 / math.sqrt(m0 * m4), 1.0 - 1e-9), m1 / m0 * math.sqrt(m2 / m4)
    d1 = 2.0 * (xm - gam ** 2) / (1.0 + gam ** 2)
    r = (gam - xm - d1 ** 2) / (1.0 - gam - d1 + d1 ** 2)
    d2 = (1.0 - gam - d1 + d1 ** 2) / (1.0 - r)
    d3 = 1.0 - d1 - d2
    q = 1.25 * (gam - d3 - d2 * r) / d1 if d1 != 0.0 else 1.0
    e = d1 * abs(q) ** m * math.gamma(1.0 + m) + 2.0 ** (m / 2.0) * math.gamma(1.0 + m / 2.0) * (d2 * abs(r) ** m + d3)
    e *= (2.0 * math.sqrt(m0)) ** m * math.sqrt(m4 / m2)
    return e ** (1.0 / m) if e > 0.0 else 0.0


def calibrated(del_raft, ws):
    """Line DEL [kN] after the log-linear calibration to the training designs."""
    c, u = R["calibration"], np.asarray(ws, float)
    return 10.0 ** (c[0] + c[1] * u + c[2] * u ** 2 + c[3] * np.log10(np.maximum(del_raft, 1e-3)))


# RAFT input from the COREWIND files

@functools.lru_cache
def structure():
    """Masses and dimensions of tower, nacelle, hub and platform."""
    text = cw.read(f"{cw.NAME}_ElastoDyn.dat")
    keys = ("TipRad", "HubRad", "OverHang", "ShftTilt", "NacCMxn", "NacCMzn", "Twr2Shft", "TowerHt", "TowerBsHt", "PtfmCMzt",
            "HubMass", "HubIner", "NacMass", "NacYIner", "YawBrMass", "PtfmRIner", "PtfmPIner", "PtfmYIner", "PreCone(1)")
    return {k: cw.value(text, k) for k in keys} | {"PtfmMass": CFG["openfast"]["changes"]["ElastoDyn"]["PtfmMass"]}


def nacelle(yaw=0.0):
    """Nacelle and yaw bearing as a point inertia that turns with the yaw angle [deg]."""
    s, a = structure(), math.radians(yaw)
    m = s["NacMass"] + s["YawBrMass"]
    x = s["NacCMxn"] * s["NacMass"] / m
    return dict(type="point_inertia", mass=m,
                moments_of_inertia=[0, 0, max(s["NacYIner"] - s["NacMass"] * s["NacCMxn"] ** 2, 0.0), 0, 0, 0],
                location=[x * math.cos(a), x * math.sin(a), s["TowerHt"] + s["NacCMzn"] * s["NacMass"] / m])


def tower():
    """Steel tube with the mass per length and bending stiffness of the ElastoDyn tower."""
    s, n = structure(), R["tower_sections"]
    tab = cw.table(cw.read(f"{cw.NAME}_ElastoDyn_tower.dat"), "HtFract", 2, "NTwInpSt")
    h = np.round(tab[:, 0], 3)
    levels, fine = np.unique(h), np.linspace(0.0, 1.0, 2001)
    mass = np.interp(fine, levels, [tab[h == v, 1].mean() for v in levels])
    soft = np.interp(fine, levels, [1.0 / tab[h == v, 2].mean() for v in levels])
    stations, rho, e = np.linspace(0.0, 1.0, n + 1), 7850.0, 2.0e11
    part = [(fine >= max(0.0, v - 0.5 / n)) & (fine <= min(1.0, v + 0.5 / n)) for v in stations]
    area, inertia = np.array([mass[p].mean() for p in part]) / rho, np.array([1.0 / soft[p].mean() for p in part]) / e
    total, diff = 16.0 * inertia / area, 4.0 * area / math.pi           # sum and difference of the squared diameters
    outer, inner = np.sqrt(0.5 * (total + diff)), np.sqrt(np.maximum(0.5 * (total - diff), 0.0))
    return dict(name="tower", type="beam", rA=[0.0, 0.0, s["TowerBsHt"]], rB=[0.0, 0.0, s["TowerHt"]], shape="circ",
                stations=stations.tolist(), d=outer.tolist(), t=(0.5 * (outer - inner)).tolist(), rho_shell=rho, E=e, G=7.93e10,
                Cd=0.0, Ca=0.0, CdEnd=0.0, CaEnd=0.0, dlsMax=(s["TowerHt"] - s["TowerBsHt"]) / n + 1e-6)


def turbine():
    s, op = structure(), T["operation"]
    tab = cw.table(cw.read(f"{cw.NAME}_ElastoDyn_blade.dat"), "BlFract", 2, "NBlInpSt")
    r, dm = s["HubRad"] + tab[:, 0] * (s["TipRad"] - s["HubRad"]), tab[:, 3]
    blade, first, second = (float(np.trapezoid(dm * r ** k, r)) for k in (0, 1, 2))
    m, ix = s["HubMass"] + 3.0 * blade, s["HubIner"] + 3.0 * second
    aero = cw.read(f"{cw.NAME}_AeroDyn15_blade.dat").splitlines()
    tab = cw.table("\n".join(aero), aero[3], 3, int(aero[3].split()[0]))
    span = tab[:, 0] / tab[-1, 0]
    polars = [cw.table(cw.read(f"Airfoils/IEA-15-240-RWT_AeroDyn15_Polar_{k:02d}.dat"), "NumAlf", 3, "NumAlf", 4)
              for k in range(len(tab))]
    rosco = {t[1].split()[0]: [float(v) for v in t[0].split()] for t in (q.split("!") for q in controller().splitlines())
             if len(t) > 1 and t[1].split() and t[1].split()[0].startswith(("PC_GS", "VS_K", "WE_Jtot"))}
    hub = s["TowerHt"] + s["Twr2Shft"] + abs(s["OverHang"]) * math.sin(abs(math.radians(s["ShftTilt"])))
    speed = op["speed"] + op["speed"][-1:] * (len(op["wind"]) - len(op["speed"]))
    return dict(
        mRNA=m, IxRNA=ix, IrRNA=ix / 2.0, xCG_RNA=s["OverHang"] + 3.0 * first * math.sin(math.radians(s["PreCone(1)"])) / m,
        hHub=hub, Zhub=hub, I_drivetrain=rosco["WE_Jtot"][0], nBlades=3, Rhub=s["HubRad"], precone=s["PreCone(1)"],
        shaft_tilt=s["ShftTilt"], overhang=s["OverHang"], aeroServoMod=2, yaw_mode=2, gear_ratio=1, Fthrust=0.0,
        blade=dict(precurveTip=float(tab[-1, 1]), presweepTip=float(tab[-1, 2]), Rtip=s["TipRad"],
                   geometry=np.c_[tab[:, 0] + s["HubRad"], tab[:, 5], tab[:, 4], tab[:, 1], tab[:, 2]].tolist(),
                   airfoils=[[float(p), f"af{k:02d}"] for k, p in enumerate(span)]),
        airfoils=[dict(name=f"af{k:02d}", relative_thickness=float(1.0 - p), data=polars[k].tolist()) for k, p in enumerate(span)],
        pitch_control=dict(GS_Angles=rosco["PC_GS_angles"], GS_Kp=rosco["PC_GS_KP"], GS_Ki=rosco["PC_GS_KI"], Fl_Kp=0.0),
        torque_control=dict(VS_KP=rosco["VS_KP"][0], VS_KI=rosco["VS_KI"][0]),
        wt_ops=dict(v=op["wind"], pitch_op=op["pitch"], omega_op=speed), tower=tower())


def platform():
    """Members with the HydroDyn geometry and drag coefficients; inertia and radiation come from the WAMIT data."""
    s, text = structure(), cw.read(f"{cw.NAME}_HydroDyn.dat")
    axial = {int(r[0]): r[1] for r in cw.table(text, "AXIAL COEFFICIENTS", 4)}
    joints = {int(r[0]): (np.array([-r[2], r[1], r[3]]), axial[int(r[4])]) for r in cw.table(text, "MEMBER JOINTS", 4, columns=5)}
    size = {int(r[0]): r[1] for r in cw.table(text, "MEMBER CROSS-SECTION", 4)}
    drag = {int(r[0]): r[1:3] for r in cw.table(text, "MEMBER-BASED HYDRODYNAMIC", 4, columns=3)}
    members = []
    for i, j1, j2, p1, p2 in cw.table(text, "-- MEMBERS --", 4, columns=5).astype(int):
        ends = sorted(((*joints[j], size[p], cd) for j, p, cd in zip((j1, j2), (p1, p2), drag[i])), key=lambda e: e[0][2])
        (a, end, da, ca), (b, _, db, cb) = ends
        n = math.dist(a, b)
        members.append(dict(name=f"m{i}", type="rigid", rA=a.tolist(), rB=b.tolist(), shape="circ", stations=[0.0, 0.01, n],
                            d=[da, da + (db - da) * 0.01 / n, db], t=[0.01] * 3, rho_shell=1e-6, potMod=True, dlsMax=2.0,
                            Cd=[ca, ca, cb], Ca=[0.0] * 3, Cd_q=[0.0] * 3, Ca_q=[0.0] * 3, CdEnd=[end, 0.0, 0.0], CaEnd=[0.0] * 3))
    body = dict(type="point_inertia", mass=s["PtfmMass"], location=[0.0, 0.0, s["PtfmCMzt"]],
                moments_of_inertia=[s["PtfmRIner"], s["PtfmPIner"], s["PtfmYIner"], 0, 0, 0])
    return dict(potModMaster=3, potFirstOrder=1, hydroPath="unused", potSecOrder=2, dlsMax=2.0, members=members,
                additional_effects=[body, nacelle()])


def mooring(x):
    """MoorPy input from the 12 line features."""
    types, points, lines = [], [], []
    for i, (heading, diameter, radius, length) in enumerate(np.asarray(x, float).reshape(3, 4), 1):
        a, d = math.radians((90.0 - heading) % 360.0), diameter / M["diameter_factor"]
        types.append(dict(name=f"chain{i}", diameter=float(diameter), mass_density=float(M["mass_factor"] * d ** 2), stiffness=float(M["stiffness_factor"] * d ** 2),
                          breaking_load=1e9, cost=0.0, transverse_added_mass=MD["ca"], tangential_added_mass=MD["ca_axial"],
                          transverse_drag=MD["cd"], tangential_drag=MD["cd_axial"]))
        for name, kind, r, z in ((f"anchor{i}", "fixed", radius * M["water_depth"], M["water_depth"]),
                                 (f"fair{i}", "vessel", M["fairlead_radius"], M["fairlead_depth"])):
            points.append(dict(name=name, type=kind, location=[float(r * math.cos(a)), float(r * math.sin(a)), -z], anchor_type="drag"))
        lines.append(dict(name=f"line{i}", endA=f"anchor{i}", endB=f"fair{i}", type=f"chain{i}", length=float(length * M["water_depth"])))
    return dict(water_depth=M["water_depth"], moorMod=0, tol=0.01, points=points, lines=lines, line_types=types,
                anchor_types=[dict(name="drag", mass=1e3, cost=1e4, max_vertical_load=0.0, max_lateral_load=1e5)])


# Platform hydrodynamics and RAFT extensions

@functools.lru_cache
def hydro():
    return cw.hydro_data()


def on_grid(w, wd, values):
    """Linear interpolation in the frequency on the last axis; `values` holds the limits before and after the data."""
    return interp1d(np.r_[0.0, wd, wd[-1] + 1e-6, 1e3], values, axis=-1)(w)


def first_order(w):
    """Added mass, damping and excitation per heading, the latter relative to the wave direction."""
    t, ab = cw.wamit_1(hydro() / "Activefloat_00.1")
    k = np.flatnonzero(t > 0)[np.argsort(2 * math.pi / t[t > 0])]
    wd, ab = 2 * math.pi / t[k], np.moveaxis(np.r_[ab[t == -1], ab[k], ab[t == 0], ab[t == 0]], 0, -1)
    t, headings, x = cw.wamit_3(hydro() / "Activefloat_00.3")
    order, k = np.argsort(headings % 360.0, kind="stable"), np.argsort(2 * math.pi / t)
    zero = np.zeros((len(headings), 6, 1))
    x = on_grid(w, 2 * math.pi / t[k], np.concatenate([zero, np.moveaxis(x[k], 0, -1), zero, zero], axis=2))
    a = np.radians(headings)[:, None]
    c, s = np.cos(a), np.sin(a)
    x = np.stack([c * x[:, 0] + s * x[:, 1], c * x[:, 1] - s * x[:, 0], x[:, 2],
                  c * x[:, 3] + s * x[:, 4], c * x[:, 4] - s * x[:, 3], x[:, 5]], axis=1)
    return *on_grid(w, wd, ab), headings[order] % 360.0, x[order]


@functools.lru_cache
def second_order(beta):
    """Frequencies, squared moduli per off-diagonal and real main diagonal of the difference-frequency loads."""
    d = np.loadtxt(hydro() / f"Activefloat_{cw.tag(beta)}.12d", skiprows=1)
    w, k = np.unique(2 * math.pi / d[:, :2], return_inverse=True)
    i, j = k.reshape(-1, 2).T
    q, dof = np.zeros((6, len(w), len(w)), complex), d[:, 4].astype(int) - 1
    q[dof, i, j] = d[:, 7] + 1j * d[:, 8]
    q[dof, j, i] = d[:, 7] - 1j * d[:, 8]
    q *= RHO * G
    return w, [[np.diag(np.abs(p) ** 2, k).copy() for k in range(1, len(w))] for p in q], [np.diag(p.real).copy() for p in q]


def rigid_motion(xi, r):
    """Translation of a point r of the platform under the six motions xi."""
    return xi[:3] + np.cross(xi[3:6].T, r).T


def member_linearization(self, w, ih=0, Xi_nodes=None, rho=RHO, r_ref=None):
    """Vectorized RAFT Member.calcHydroLinearization for rigid circular members."""
    from raft.helpers import translateMatrix3to6DOF
    if self.type != "rigid":
        return self.original_linearization(w, ih=ih, Xi_nodes=Xi_nodes, rho=rho, r_ref=r_ref)
    ref = self.nodeList[0].r[:3] if r_ref is None else r_ref
    b, f = np.zeros((self.nDOF, self.nDOF)), np.zeros((self.nDOF, len(w)), complex)
    xi, k = np.zeros((self.nDOF, len(w)), complex) if Xi_nodes is None else Xi_nodes, math.sqrt(8.0 / math.pi) * 0.5 * rho
    for i in np.flatnonzero(self.r[:self.ns, 2] < 0):
        rel = self.u[ih, i] - 1j * w * rigid_motion(xi, self.r[i] - self.nodeList[0].r[:3])
        axial = (rel * self.q[:, None]).sum(axis=0) * self.q[:, None]
        along, across = (np.sqrt(0.5 * (np.abs(v) ** 2).sum()) for v in (axial, rel - axial))
        cd, cd_end, d, length = (np.interp(self.ls[i], self.stations, self.Cd_p1), np.interp(self.ls[i], self.stations, self.Cd_End),
                                 self.ds[i], self.dls[i])
        self.Bmat[i] = k * along * abs(np.pi * d * self.drs[i]) * cd_end * self.qMat + k * across * d * length * cd * (self.p1Mat + self.p2Mat)
        b[:6, :6] += translateMatrix3to6DOF(self.Bmat[i], self.r[i] - ref)
    return b, f


def member_excitation(self, ih, r_ref=None):
    """Vectorized RAFT Member.calcDragExcitation for rigid members."""
    if self.type != "rigid":
        return self.original_excitation(ih, r_ref=r_ref)
    f = np.zeros((self.nDOF, self.u.shape[3]), complex)
    for i in np.flatnonzero(self.r[:self.ns, 2] < 0):
        p = self.F_exc_drag[i] = self.Bmat[i] @ self.u[ih, i]
        f[:3] += p
        f[3:6] += np.cross(self.r[i] - (self.nodeList[0].r[:3] if r_ref is None else r_ref), p.T).T
    return f


@functools.lru_cache
def raft_module():
    """RAFT with the extended platform class; loads only wisdem.ccblade instead of the whole WISDEM package."""
    import importlib.util
    import sys
    import types
    if "wisdem" not in sys.modules:
        spec = importlib.util.find_spec("wisdem")
        if spec is not None and spec.submodule_search_locations is not None:
            sys.modules["wisdem"] = types.ModuleType("wisdem")
            sys.modules["wisdem"].__path__ = list(spec.submodule_search_locations)
    import raft
    import raft.raft_fowt as rf
    from raft.helpers import rotationMatrix
    from raft.raft_member import Member
    Member.original_linearization, Member.original_excitation = Member.calcHydroLinearization, Member.calcDragExcitation
    Member.calcHydroLinearization, Member.calcDragExcitation = member_linearization, member_excitation
    text = cw.read(f"{cw.NAME}_HydroDyn.dat")
    volume, damping = cw.value(text, "PtfmVol0"), cw.table(text, "AddBLin", 0, 6, 6)
    stiffness = RHO * G * cw.hydrostatics(hydro() / "Activefloat_00.hst")
    tower_damping = 2.0 * R["tower_damping"] / (2.0 * math.pi * R["tower_frequency"])
    base, transformation = rf.FOWT, {}

    class Activefloat(base):
        pose = None                                      # platform rotation used for the rotor aerodynamics

        def readHydro(self):
            a, b, self.BEM_headings, x = first_order(self.w)
            self.A_BEM[:6, :6], self.B_BEM[:6, :6] = RHO * a, self.w * RHO * b
            self.X_BEM = np.zeros((len(x), self.nDOF, self.nw), complex)
            self.X_BEM[:, :6] = RHO * G * x

        def readQTF(self, *args, **kw):
            """Read per wave heading in calcHydroForce_2ndOrd."""

        def calcHydroForce_2ndOrd(self, beta, S0, **kw):
            """Mean drift and difference-frequency force from the wave spectrum (Pinkster 1980)."""
            w, diagonals, main = second_order(round(math.degrees(beta)))
            s, dw = np.interp(w, self.w, S0, left=0, right=0), w[1] - w[0]
            f, mean = np.zeros((self.nDOF, self.nw)), np.zeros(self.nDOF)
            for k in range(6):
                sf = np.r_[0.0, [8.0 * float(np.sum(s[:-m] * s[m:] * diagonals[k][m - 1])) * dw for m in range(1, len(w))]]
                mean[k] = 2.0 * float(np.sum(s * main[k])) * dw
                f[k] = np.sqrt(2.0 * np.interp(self.w - self.w[0], w - w[0], sf, left=0, right=0) * self.dw)
            return mean, np.c_[f[:, 1:], np.zeros(self.nDOF)]

        def computeDerivativeTransformationMatrix(self):
            key = self.nDOF, self.nFullDOF
            if key not in transformation:
                transformation[key] = super().computeDerivativeTransformationMatrix().copy()
            self.dT = transformation[key]
            return self.dT

        def calcTurbineConstants(self, case, ptfm_pitch=0):
            if not self.rotorList or self.pose is None:
                return super().calcTurbineConstants(case, ptfm_pitch)
            rotor = self.rotorList[0]
            saved, rotor.R_ptfm = np.array(rotor.R_ptfm), rotationMatrix(*self.pose)
            super().calcTurbineConstants(case, ptfm_pitch)
            rotor.R_ptfm = saved
            rotor.setYaw()

        def calcStatics(self):
            super().calcStatics()
            n = self.nDOF
            self.C_hydro, self.W_hydro, self.B_struc, self.V = np.zeros((n, n)), np.zeros(n), tower_damping * self.C_elast, volume
            self.C_hydro[:6, :6], self.W_hydro[2] = stiffness, RHO * G * volume
            self.B_struc[:6, :6] += damping
    rf.FOWT = Activefloat
    return raft


# Line dynamics

def banded(diagonal, upper=None):
    """Block-tridiagonal matrix (n, 3, 3) with symmetric off-diagonal blocks (n - 1, 3, 3) in banded storage."""
    ab = np.zeros((11, 3 * len(diagonal)))
    for a in range(3):
        for b in range(3):
            ab[5 + a - b, b::3] = diagonal[:, a, b]
            if upper is not None:
                ab[2 + a - b, 3 + b::3] = ab[8 + a - b, b:-3:3] = upper[:, a, b]
    return ab


def line_dynamics(line, w, sources, iterations=40, tolerance=0.01, relaxation=0.8):
    """Fairlead tension amplitudes for fairlead motions `sources` (n, 3, w); nodal chain model with linearized drag.

    A line resting on the seabed starts at its last grounded node. Returns the amplitudes and whether the line rests."""
    from moorpy.helpers import get_horizontal_oop_vec
    x, y, z, tension = line.getLineCoords(0.0, n=line.nNodes)
    grounded = np.flatnonzero((z <= 1e-3 - M["water_depth"]) & (tension < 1e3))
    slack, start = len(grounded) > 0, grounded[-1] if len(grounded) else 0
    pos, tension = np.c_[x, y, z][start:], tension[start:]
    c, d, ea, first = line.type, line.type["d_vol"], line.type["EA"], 0 if slack else 1
    h = get_horizontal_oop_vec(np.array(line.rA, float), np.array(line.rB, float))
    step = np.diff(pos, axis=0)
    le = np.linalg.norm(step, axis=1)
    t = step / le[:, None]
    p = np.cross(t, h)
    tt, pp, hh = t[:, :, None] * t[:, None], p[:, :, None] * p[:, None], np.outer(h, h)
    col = lambda v: v[:, None, None]                     # noqa: E731
    stiff = col(ea / le) * tt + col(np.maximum(0.5 * (tension[:-1] + tension[1:]), 1.0) / le) * (hh + pp)
    axial = R["line_damping"] * math.sqrt(ea * c["m"])   # damping coefficient per segment, independent of its length
    added = col(RHO * math.pi / 4.0 * d ** 2 * le / 2.0) * (c["Ca"] * (hh + pp) + c["CaAx"] * tt)
    drag = 0.5 * RHO * d * le / 2.0 * math.sqrt(8.0 / math.pi)

    def nodal(e):
        """Sum of the element values at the free nodes."""
        out = np.zeros((len(pos), *e.shape[1:]))
        out[:-1] += e
        out[1:] += e
        return out[first:-1]
    mass, k, damp, share = nodal(col(c["m"] * 0.5 * le) * np.eye(3) + added), nodal(stiff), nodal(axial * tt), nodal(0.5 * le)
    ground = pos[first:-1, 2] <= 1e-3 - M["water_depth"]
    ground[0] &= not slack
    k[ground, 2, 2] += MD["kb"] * d * share[ground]
    damp[ground, 2, 2] += MD["cb"] * d * share[ground]
    ab_m, ab_k, ab_c = banded(mass), banded(k, -stiff[first:-1]), banded(damp, -axial * tt[first:-1])
    xb, n = np.array(sources), len(k)
    s = np.ones(n) if slack else np.cumsum(le)[:n] / le.sum()
    amp, last = s[:, None, None] * xb[:, None], None
    for it in range(iterations):
        v, sigma, bd = amp * w, np.zeros(n), np.zeros((n, 3, 3))
        for shift in (-1, 0):                            # elements before and after each node
            e = np.arange(first, first + n) + shift
            ok = np.flatnonzero(e >= 0)
            e = e[ok]
            st, sp, sh = (math.sqrt(0.5) * np.sqrt((np.abs(np.einsum("snjw,nj->snw", v[:, ok], q)) ** 2).sum(axis=(0, 2)))
                          for q in (t[e], p[e], np.tile(h, (len(e), 1))))
            bd[ok] += col(drag[e]) * (c["Cd"] * (col(sh) * hh + col(sp) * pp[e]) + c["CdAx"] * col(st) * tt[e])
            sigma[ok] = np.max([sigma[ok], st, sp, sh], axis=0)
        ab_d, new = banded(bd), np.zeros_like(amp)
        for i, om in enumerate(w):
            rhs = np.zeros((3 * n, len(xb)), complex)
            rhs[-3:] = (stiff[-1] + 1j * om * axial * tt[-1]) @ xb[:, :, i].T
            ab = ab_k - om * om * ab_m + 1j * om * (ab_c + ab_d)
            new[..., i] = solve_banded((5, 5), ab, rhs, overwrite_ab=True, check_finite=False).T.reshape(len(xb), n, 3)
        amp = relaxation * new + (1.0 - relaxation) * amp if it else new
        if last is not None and np.all(np.abs(sigma - last) <= tolerance * np.maximum(last, 1e-9)):
            break
        last = sigma
    return (ea / le[-1] + 1j * w * axial) * np.einsum("j,sjw->sw", t[-1], xb - amp[:, -1]), slack


class Turbine:
    """One turbine whose mooring and weather change from case to case."""

    def __init__(self):
        import moorpy
        self.moorpy, raft = moorpy, quiet(raft_module)
        self.model = quiet(raft.Model, dict(
            settings=dict(min_freq=R["f_min"], max_freq=R["f_max"], XiStart=0.1, nIter=R["iterations"], staticsMod=0, forcingsMod=0),
            site=dict(water_depth=M["water_depth"], rho_water=RHO, rho_air=T["air_density"], mu_air=T["air_density"] * R["air_viscosity"],
                      shearExp_air=R["wind_shear"], shearExp_water=0.12, g=G),
            turbine=turbine(), platform=platform(), mooring=mooring(geometry(scaled_base()))))
        self.fowt = self.model.fowtList[0]
        self.f = self.model.w / (2.0 * math.pi)

    def set_mooring(self, x):
        ms = self.moorpy.System()
        quiet(ms.parseYAML, mooring(x))
        for ln in ms.lineList:
            ln.nNodes = M["segments"] + 1
        ms.bodyList[0].type = -1
        quiet(ms.transform, trans=[0.0, 0.0], rot=0.0)
        quiet(ms.initialize)
        n = self.fowt.nDOF
        self.fowt.ms, self.fowt.moorMod, self.fowt.F_moor0, self.fowt.C_moor = ms, 0, np.zeros(n), np.zeros((n, n))

    def motions(self, g):
        """Solve statics and dynamics for the global features g; returns the motions due to waves and to wind."""
        ws, ti, hs, tp, yaw = (float(g[i]) for i in (0, 3, 8, 9, 10))
        wd = math.degrees(math.atan2(g[1], g[2]))
        wd = round(2 * wd) / 2 if abs(wd - round(2 * wd) / 2) < 1e-3 else wd
        fowt, turn = self.fowt, -wd + yaw
        wave = (math.copysign(15.0 * math.floor(abs(wd) / 15.0 + 0.5), -wd) + 180.0) % 360.0 - 180.0
        wave = 180.0 if wave == -180.0 else wave
        case = dict(wind_speed=ws, wind_heading=-wd, turbulence=ti * ws / (0.75 * ws + 5.6), turbine_status="operating",
                    turbine_heading=turn, wave_spectrum="JONSWAP", wave_period=tp, wave_height=hs, wave_heading=wave, wave_gamma=1.0,
                    current_speed=0.0, current_heading=0.0)
        fowt.pointLoads, fowt.pose = [], None
        fowt.rotorList[0].setYaw(turn)
        fowt.pointInertias[1]["r"] = np.array(nacelle(turn)["location"])
        vars(fowt).pop("Fhydro_2nd_mean", None)
        fowt.setPosition(np.zeros(fowt.nDOF))
        fowt.calcStatics()
        quiet(self.model.solveStatics, dict(case))
        fowt.pose = fowt.r6[3:6].copy()                  # rotor loads at the mean platform rotation
        quiet(self.model.solveStatics, dict(case))
        quiet(self.model.solveDynamics, case)
        fowt.pointLoads = [dict(f=fowt.Fhydro_2nd_mean[0, :6].copy(), r=np.zeros(3))]
        del fowt.Fhydro_2nd_mean
        quiet(self.model.solveStatics, dict(case))       # mean position with wave drift
        return [fowt.Xi[0].copy(), self.response(fowt.f_aero.sum(axis=2) / math.sqrt(2.0 * math.pi))]

    def response(self, force, f_max=math.inf):
        out = np.zeros((self.fowt.nDOF, len(self.f)), complex)
        k = np.flatnonzero(self.f <= f_max)
        out[:, k] = np.linalg.solve(np.moveaxis(self.fowt.Z[:, :, k], 2, 0), force[:, k].T[..., None])[..., 0].T
        return out

    def tensions(self, motions):
        """Tension spectra [N2 s/rad] at the fairleads, tension Jacobian and transfer function in the tower band."""
        ms, w = self.fowt.ms, self.model.w
        jac = ms.getCoupledStiffness(lines_only=True, tensions=True)[1][len(ms.lineList):]
        band = (self.f >= R["tower_band"][0]) & (self.f <= R["tower_band"][1])
        psd, tower = [], []
        for ln, j in zip(ms.lineList, jac):
            end, chord = np.asarray(ln.rB, float), np.asarray(ln.rB, float) - np.asarray(ln.rA, float)
            unit = np.outer(chord / np.linalg.norm(chord), np.full(len(w), 1e-6))
            amp, slack = line_dynamics(ln, w, [*(rigid_motion(xi, end - self.fowt.r6[:3]) for xi in motions), unit])
            h = amp[-1] / 1e-6
            amp = amp[:-1] + (np.array([j @ xi[:6] for xi in motions]) if slack else 0.0)
            psd.append(0.5 * (np.abs(amp) ** 2).sum(axis=0) / (w[1] - w[0]))
            tower.append((math.sqrt(np.mean(np.abs(h[band]) ** 2)) / 1e6,
                          math.degrees(np.angle(h[np.argmin(np.abs(self.f - R["tower_frequency"]))]))))
        return np.array(psd), jac, np.array(tower)

    def __call__(self, x, g, meander=(0.0, 0.0, 0.0)):
        """Results for 12 line features and 12 global features. `meander`: standard deviations of the surge force [MN] and
        the yaw moment [MNm] from wake meandering and its frequency [Hz].

        Forces in kN, positions in m and deg: DEL and its value with meandering, mean, standard deviation in total, per
        frequency band and from meandering, transfer function in the tower band; mean pose and motions."""
        self.set_mooring(x)
        motions = self.motions(g)
        psd, jac, tower = self.tensions(motions)
        dw, df = self.model.w[1] - self.model.w[0], self.f[1] - self.f[0]
        deg = np.r_[np.ones(3), np.full(3, 180.0 / math.pi)]
        fatigue = lambda s: np.array([dirlik_del(self.f, 2.0 * math.pi * p) / 1e3 for p in s])            # noqa: E731
        spread = lambda xi: np.sqrt(0.5 * sum(np.abs(v[:6]) ** 2 for v in xi).sum(axis=1)) * deg           # noqa: E731
        edges = R["bands"]
        out = dict(dl=fatigue(psd), t_mean=self.fowt.ms.getTensions()[3:] / 1e3, t_std=np.sqrt(psd.sum(axis=1) * dw) / 1e3,
                   t_band=np.array([[np.sqrt(2.0 * math.pi * p[(self.f >= a) & (self.f < b)].sum() * df) / 1e3
                                     for a, b in zip(edges, edges[1:])] for p in psd]),
                   pose=self.fowt.r6 * deg, motion=spread(motions), tower=tower[:, 0], tower_phase=tower[:, 1])
        out |= dict(dl_meander=out["dl"], t_std_meander=np.zeros(3), motion_meander=np.zeros(6))
        fx, mz, fm = meander
        if (fx > 1e-6 or mz > 1e-6) and fm > 1e-5:
            c, (lo, hi) = R["meander"], R["meander"]["corner_range"]
            s = 1.0 / (1.0 + (self.f / min(hi, max(lo, c["corner"] * fm))) ** 4)
            s /= s.sum() * df
            forces = np.zeros((2, self.fowt.nDOF, len(s)))
            forces[0, 0], forces[1, 5] = (np.sqrt(2.0 * (v * 1e6) ** 2 * s * df) if v > 1e-6 else 0.0 for v in (fx, mz))
            xi = [self.response(f, c["max_frequency"]) for f in forces]
            extra = 0.5 * sum(np.abs(jac @ v[:6]) ** 2 for v in xi) / dw
            out |= dict(dl_meander=fatigue(psd + extra), t_std_meander=np.sqrt(extra.sum(axis=1) * dw) / 1e3, motion_meander=spread(xi))
        return out

    def features(self, x, g):
        """Nine node features: calibrated line DEL [kN] and motions [m, deg]."""
        r = self(x, g)
        return np.r_[calibrated(r["dl"], g[0]), r["motion"]]
