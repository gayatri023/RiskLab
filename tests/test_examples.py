"""The example scripts must run and print the analytically known values."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_library_tour_reproduces_analytic_values():
    out = load("library_tour").main()
    assert out["bamdp_value_h2"] == pytest.approx(0.5 + 1 / 3 + 1 / 4, abs=1e-4)
    assert out["bamdp_first_action"] == 0
    assert out["tiger_values"] == pytest.approx([-1.0, -2.0, 2.72], abs=0.01)
    assert out["tiger_belief_after_1_and_2_hears"] == pytest.approx([0.85, 0.9698], abs=1e-4)
    assert out["policy_by_alpha"] == {1.0: "gamble", 0.3: "safe"}
    assert out["cvar_of_gamble"][1.0] == pytest.approx(1.2) and out["cvar_of_gamble"][0.3] == pytest.approx(-2.0)
    # hazard generalisation: only short bouts observed, yet the length-4 hazard falls too
    assert out["hazard_after_10_short_bouts"][3] < out["hazard_prior"][3]
