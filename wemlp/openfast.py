"""OpenFAST v3.4.1 and TurbSim input files, written from the user's copy of the COREWIND model."""
import importlib.util
import math
import os
import re
import shutil
from pathlib import Path

from . import CFG
from .cases import nearest, wrap
from .corewind import NAME, folder, hydro_data, read, tag
from .mooring import moordyn_file, moordyn_text, static_state

O = CFG["openfast"]                                      # noqa: E741
FILES = dict(main=".fst", ElastoDyn="_ElastoDyn.dat", AeroDyn="_AeroDyn15.dat", HydroDyn="_HydroDyn.dat",
             InflowWind="_InflowFile.dat", ServoDyn="_ServoDyn.dat")
LINKS = dict(EDFile="ElastoDyn", AeroFile="AeroDyn", HydroFile="HydroDyn", InflowFile="InflowWind", ServoFile="ServoDyn",
             MooringFile="MoorDyn")


def find(lines, key):
    """Index of the line whose second column is `key`, or of the section header with that text; "key#2" is the second match."""
    key, _, n = key.partition("#")
    column = re.compile(rf'\s*("[^"]*"|\S+)(\s+[-+.\d]+)*\s+{re.escape(key)}(?!\S)')
    hits = [i for i, s in enumerate(lines) if column.match(s) or (s.startswith(("---", "===")) and key in s)]
    return hits[int(n or 1) - 1]


def edit(text, changes):
    """Apply changes by key: a value replaces the first column, None drops the line, a list gives new lines ("_" = old line)."""
    lines = text.splitlines()
    for key, new in changes.items():
        i = find(lines, key)
        if new is None:
            del lines[i]
        elif isinstance(new, list):
            lines[i:i + 1] = [lines[i] if s == "_" else str(s) for s in new]
        else:
            lines[i] = f"{new} {key.partition('#')[0]}"
    return "\n".join(lines) + "\n"


def edit_rows(text, marker, n, change):
    """Rewrite the n table rows below the two header lines that start with `marker`."""
    lines = text.splitlines()
    i = next(k for k, s in enumerate(lines) if s.split()[:1] == [marker]) + 2
    lines[i:i + n] = [" ".join(change(s.split())) for s in lines[i:i + n]]
    return "\n".join(lines) + "\n"


def outputs(text, channels):
    head = text[:re.search(r"^\s*OutList.*$", text, re.M).end()]
    return "\n".join([head, *(f'"{c}"' for c in channels), "END of the output list", ""])


def templates():
    """The COREWIND module files with all changes that do not depend on the case."""
    out = {}
    for module, suffix in FILES.items():
        out[module] = edit(read(NAME + suffix), O["changes"][module])
        if module in O["channels"]:
            out[module] = outputs(out[module], O["channels"][module])
    out["ServoDyn"] = edit(out["ServoDyn"], {"DLL_FileName": f'"{controller_library()}"'})
    out["AeroDyn"] = edit_rows(out["AeroDyn"], "TwrElev", 11, lambda c: [*c[:3], "0.1", "0"])        # turbulence, buoyancy
    h = edit_rows(out["HydroDyn"], "JointID", 14, lambda c: [c[0], f"{0 - float(c[2]):g}", *c[1:2], *c[3:]])       # +90 deg about z
    h = edit_rows(h, "SimplCd", 1, lambda c: ["0", "0", *c])
    out["HydroDyn"] = edit_rows(h, "MemberID", 7, lambda c: [*c, "0", "0", "0", "0"])
    return out


def controller():
    """ROSCO 2.10 file DISCON.IN with the gains of the COREWIND controller."""
    text, c = read("DISCON.IN"), O["controller"]
    values = {k: re.search(rf"^([^!\n]*)!\s*{k}\b", text, re.M).group(1).split() for k in c["copy"]}
    lines = [f"{v} ! {k}" for k, v in c["set"].items()]
    lines += [f"{' '.join(format(float(v), c['copy'][k]) for v in old)} ! {k}" for k, old in values.items()]
    return "\n".join(["ROSCO 2.10 controller file", "", *lines, ""])


def controller_library():
    """Path of the ROSCO library: environment variable WEMLP_ROSCO or the installed package rosco."""
    spec = importlib.util.find_spec("rosco")
    found = [os.environ["WEMLP_ROSCO"]] if "WEMLP_ROSCO" in os.environ else \
        [str(p) for d in (spec.submodule_search_locations if spec else []) for p in Path(d).glob("lib/libdiscon.*")]
    if not found:
        raise SystemExit("ROSCO library not found: pip install rosco==2.10.4 or set WEMLP_ROSCO")
    return found[0]


def initial_state(ws):
    """ElastoDyn start values of the nearest wind speed for wind direction 0."""
    s = dict(zip(O["initial_keys"], nearest(O["initial"], ws)))
    pitch = s.pop("BlPitch")
    return s | {f"BlPitch({i})": pitch for i in (1, 2, 3)}


def write_turbine(target, name, template, rows, changes, segments=None):
    """Write the seven input files of one turbine; `changes` holds the case-dependent values per module."""
    links = {k: f'"{name}_{m}.dat"' for k, m in LINKS.items()}
    for module, text in template.items():
        extra = changes.get(module, {}) | (links if module == "main" else {})
        (Path(target) / (f"{name}.fst" if module == "main" else f"{name}_{module}.dat")).write_text(edit(text, extra))
    (Path(target) / f"{name}_MoorDyn.dat").write_text(moordyn_text(rows, *([segments] if segments else [])))


def case_changes(c, wind):
    """Case-dependent values: start position, nacelle yaw, waves and wind field."""
    ws, wd, a = c["ws"], c["wd"], math.radians(-c["wd"])
    s = initial_state(ws)
    turn = lambda x, y: (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))       # noqa: E731
    s["PtfmSurge"], s["PtfmSway"] = turn(s["PtfmSurge"], s["PtfmSway"])
    s["PtfmRoll"], s["PtfmPitch"] = turn(s["PtfmRoll"], s["PtfmPitch"])
    if c["start_static"]:
        with moordyn_file(c["rows"]) as path:
            s["PtfmSurge"], s["PtfmSway"], s["PtfmYaw"] = static_state(path, ws, wd)[3:]
    beta = wrap(math.copysign(15.0 * math.floor(abs(wd) / 15.0 + 0.5), -wd))
    waves = {"WaveHs": c["hs"], "WaveTp": c["tp"], "WaveDir": beta, "PotFile": f'"HydroData_global/Activefloat_{tag(beta)}"'}
    return dict(ElastoDyn={k: f"{v:.3f}" for k, v in s.items()} | {"NacYaw": wrap(c["yaw"] - wd)},
                HydroDyn=waves | {f"WaveSeed({i})": v for i, v in enumerate(c["wave_seeds"], 1)},
                InflowWind={"PropagationDir": wd, "HWindSpeed": ws, "URef": ws, "Filename_BTS": f'"{wind}"'})


def turbsim(changes):
    """TurbSim v2 input file with the values of config.yml, partly replaced by `changes`."""
    text = ["TurbSim v2 input file", ""]
    for i, (section, values) in enumerate(CFG["turbsim"].items()):
        text += [""] * (i > 0) + [f"--- {section} ---"] + [f"{changes.get(k, v)} {k}" for k, v in values.items()]
    return "\n".join(text + ["", ""])


def wind_field(c):
    """TurbSim input for the field of case c; wider boxes keep the grid spacing."""
    grid = CFG["turbsim"]["Turbine and grid"]
    n = round(grid["NumGrid_Y"] * c["width"] / grid["GridWidth"])
    return turbsim(dict(RandSeed1=c["wind_seeds"][0], RandSeed2=c["wind_seeds"][1], URef=f"{c['ws']:.4f}",
                        IECturbc=f'"{c["ti"]:.2f}"', GridWidth=c["width"], NumGrid_Y=n))


def prepare(target):
    """Copy blade, tower and airfoil files and write controller and platform data next to the case files."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for part in ("ElastoDyn_blade", "ElastoDyn_tower", "AeroDyn15_blade"):
        shutil.copy(folder() / f"{NAME}_{part}.dat", target)
    shutil.copy(folder() / "Cp_Ct_Cq.IEA15MW.txt", target)
    shutil.copytree(folder() / "Airfoils", target / "Airfoils", dirs_exist_ok=True)
    (target / "DISCON.IN").write_text(controller())
    shutil.copytree(hydro_data(), target / "HydroData_global", dirs_exist_ok=True)


def write_cases(cases, target):
    """Write the input files of all cases: <target>/<name>.fst and <target>/wind/<field>.inp."""
    target, template = Path(target), templates()
    (target / "wind").mkdir(parents=True, exist_ok=True)
    for c in cases:
        write_turbine(target, c["name"], template, c["rows"], case_changes(c, f"wind/{c['field']}.bts"))
        (target / "wind" / f"{c['field']}.inp").write_text(wind_field(c))
