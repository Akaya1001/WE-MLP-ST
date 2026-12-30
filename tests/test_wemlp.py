"""Fast checks without the COREWIND model; the last two run only if WEMLP_MODEL is set."""
import os
from pathlib import Path

import numpy as np
import pytest

from wemlp import CFG, cases, load_config, mooring, openfast, turbine
from wemlp.dataset import damage_equivalent_load
from wemlp.predict import Ensemble

ROWS = mooring.lines([(70, 700, 0.15, 0.45), (190, 760, 0.16, 0.5), (310, 640, 0.14, 0.4)])
REFERENCE = [14495, 18815, 28611, 63638, 17898, 5322.8, 186.15, 102.91, 48.054, 21.916, 4.4087, 0.98796]
FD_REFERENCE = [141.05, 103.5, 48.816, 1.576, 1.4741, 0.021892, 0.063019, 0.35956, 0.21662]
needs_model = pytest.mark.skipif("WEMLP_MODEL" not in os.environ, reason="WEMLP_MODEL is not set")


def inputs(rows, ws=9.0, wd=45.0):
    return mooring.features(rows, [(ws, wd)]), np.array([turbine.features(ws, wd, 6.0)])


def test_prediction_of_the_base_mooring():
    y = Ensemble("d19b_stern")(*inputs(mooring.scaled_base(), 11.0, 0.0))[0]
    np.testing.assert_allclose(y, REFERENCE, rtol=1e-3)


def test_lines_are_interchangeable():
    x, g = inputs(ROWS)
    turned = np.concatenate([np.roll(x[:, :12].reshape(1, 3, 4), 1, axis=1).reshape(1, 12), np.roll(x[:, 12:15], 1, axis=1), x[:, 15:]], 1)
    a, b = (Ensemble("d19b_stern")(v, g)[0] for v in (x, turned))
    np.testing.assert_allclose(np.roll(a[6:9], 1), b[6:9], rtol=1e-4)
    np.testing.assert_allclose(np.delete(a, [6, 7, 8]), np.delete(b, [6, 7, 8]), rtol=1e-4)


def test_own_config_changes_only_its_entries(tmp_path, monkeypatch):
    own = tmp_path / "own.yml"
    own.write_text("turbine: {rotor_radius: 100.0}")
    monkeypatch.setenv("WEMLP_CONFIG", str(own))
    new = load_config(Path(openfast.__file__).parent, "WEMLP_CONFIG")
    assert new["turbine"].pop("rotor_radius") == 100.0
    assert list(new) == list(CFG) and new["turbine"].items() <= CFG["turbine"].items() and new["mooring"] == CFG["mooring"]


def test_case_plan():
    plan = cases.plan(with_extended=False)
    assert len(plan) == 3581
    assert len({c["field"] for c in plan}) == 84
    assert sum(c["split"] == "val" for c in plan) == 249


def test_damage_equivalent_load_of_a_sine():
    t = np.arange(0, 1000, 0.05)
    assert damage_equivalent_load(3.0 * np.sin(2 * np.pi * 0.1 * t), 0.05, 3) == pytest.approx(6.0 * 0.1 ** (1 / 3), rel=0.01)


def test_segment_rule_and_input_editing():
    assert all(38 <= n <= 42 for n in mooring.segments(ROWS))
    text = "--- A ---\n1.0 Alpha - first\n2.0 Beta - second\n3.0 Beta - third\n"
    changed = openfast.edit(text, {"Alpha": 5, "Beta#2": ["_", "4.0 Gamma"], "Beta": None})
    assert changed == "--- A ---\n5 Alpha\n3.0 Beta - third\n4.0 Gamma\n"


@needs_model
def test_input_files(tmp_path):
    pytest.importorskip("rosco")
    c = cases.plan(with_extended=False)[0]
    openfast.write_cases([c], tmp_path)
    assert len(list(tmp_path.glob("*.dat"))) == 6 and (tmp_path / f"{c['name']}.fst").is_file()


@needs_model
def test_frequency_domain_features():
    pytest.importorskip("raft")
    from wemlp.raft import Turbine
    x, g = inputs(mooring.scaled_base(), 11.0, 0.0)
    np.testing.assert_allclose(Turbine().features(x[0, :12], g[0]), FD_REFERENCE, rtol=1e-3)
