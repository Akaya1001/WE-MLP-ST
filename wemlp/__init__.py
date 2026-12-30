"""Simulation set-up and star-network surrogate for one floating 15 MW turbine."""
import os
from pathlib import Path

import yaml


def update(old, new):
    """Nested dictionary `old` with the values of `new`; the order of the entries stays."""
    return old | {k: update(old[k], v) if isinstance(v, dict) and isinstance(old.get(k), dict) else v for k, v in new.items()}


def load_config(folder, variable):
    """Constants in <folder>/config.yml, changed by the file that the environment variable names."""
    config = yaml.safe_load((folder / "config.yml").read_text())
    return update(config, yaml.safe_load(Path(os.environ[variable]).read_text())) if os.environ.get(variable) else config


CFG = load_config(Path(__file__).parent, "WEMLP_CONFIG")
TARGETS = ["Power", "DEL_flap", "DEL_edge", "DEL_tower_FA", "DEL_tower_SS", "DEL_torsion",
           "DEL_line1", "DEL_line2", "DEL_line3", "surge", "sway", "yaw"]
