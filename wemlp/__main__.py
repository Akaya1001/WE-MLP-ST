"""Command line: python -m wemlp {predict, decks, table, train}."""
import argparse
from pathlib import Path

import numpy as np

from . import TARGETS


def design(text):
    """Three lines "heading:anchor radius:chain diameter:slack factor", separated by commas."""
    return [tuple(map(float, line.split(":"))) for line in text.split(",")]


def predict(a):
    from . import mooring, turbine
    from .predict import Ensemble
    rows = mooring.lines(design(a.design)) if a.design else mooring.scaled_base()
    g = np.array(turbine.features(a.ws, a.wd, a.ti, a.hs, a.tp, a.yaw))
    x = mooring.features(rows, [(a.ws, a.wd)])[0]
    if a.raft:
        from .raft import Turbine
        x = np.r_[x, Turbine().features(x[:12], g)]
    y = Ensemble("d20b_stern" if a.raft else "d19b_stern").members(x[None], g[None])[:, 0]
    for name, mean, std in zip(TARGETS, y.mean(0), y.std(0)):
        print(f"{name:13s}{mean:10.2f} +- {std:.2f}")


def decks(a):
    from .cases import plan
    from .openfast import prepare, write_cases
    cases = [c for c in plan(not a.groups or "extended" in a.groups) if not a.groups or c["group"] in a.groups][:a.limit]
    prepare(a.folder)
    write_cases(cases, a.folder)
    print(f"{len(cases)} cases, {len({c['field'] for c in cases})} wind fields in {a.folder}")


def table(a):
    from .cases import plan
    from .dataset import build
    from .raft import Turbine
    build(plan(), a.results, a.out, Turbine() if a.raft else None)


def train(a):
    from .train import train as run
    run(a.table, a.folder)


def main():
    p = argparse.ArgumentParser(prog="wemlp", description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("predict", help="mean and spread of the 12 targets for one operating point")
    q.add_argument("--design", help=design.__doc__)
    for name, default in (("ws", 11.0), ("wd", 0.0), ("ti", 6.0), ("hs", None), ("tp", None), ("yaw", 0.0)):
        q.add_argument(f"--{name}", type=float, default=default)
    q.add_argument("--raft", action="store_true", help="add the frequency-domain features (needs WEMLP_MODEL)")
    q.set_defaults(run=predict)
    q = sub.add_parser("decks", help="OpenFAST and TurbSim input files of the training cases")
    q.add_argument("folder", type=Path)
    q.add_argument("--groups", nargs="*", help="grid sea yaw weather scaled chain asymmetric headings relocation extended")
    q.add_argument("--limit", type=int)
    q.set_defaults(run=decks)
    q = sub.add_parser("table", help="training table from the OpenFAST results")
    q.add_argument("results", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--raft", action="store_true")
    q.set_defaults(run=table)
    q = sub.add_parser("train", help="five networks from a training table")
    q.add_argument("table", type=Path)
    q.add_argument("folder", type=Path)
    q.set_defaults(run=train)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
