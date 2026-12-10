import tomllib
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from two_link_jump.cycle import COPPER_J_PER_KG_K, best_for_count, crouch
from two_link_jump.families import Curve
from two_link_jump.model import G
from two_link_jump.shape import ShapeProblem, certify_shape, crouch_heat_lower, family_from_config

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", message="Solution may be inaccurate")


@pytest.fixture(scope="module")
def r100():
    fam, task = family_from_config(tomllib.loads((ROOT / "configs/shape_r100_stack.toml").read_text(encoding="utf-8")), ROOT)
    return replace(fam, ratio=4.0), task


def rise_at(fam, task, x, jumps, k):
    r = best_for_count(fam.leg_at(x), fam.drive_at(x), fam.ratio, jumps, fam.thermal_at(x), task["crouch_time_s"],
                       task["allowed_winding_rise_k"], task["usable_battery_j"], k)
    return r.certificate.push["takeoff_com_speed_m_s"] ** 2 / (2 * G)


def test_curve_kinds():
    x = np.linspace(0, 1, 5)
    assert Curve(x, 2 * x + 1).kind == "affine"
    assert Curve(x, x**2).kind == "convex"
    assert Curve(x, np.sqrt(x + 1)).kind == "concave"
    with pytest.raises(ValueError):
        Curve(x, -x).kind


def test_r100_family_is_the_catalogue_motor_at_x_1(r100):
    fam, _ = r100
    base = tomllib.loads((ROOT / "configs/ishiyama_r100.toml").read_text(encoding="utf-8"))
    d = fam.drive_at(1.0)
    assert d.kt == pytest.approx(base["drive"]["kt"]["value"]) and d.resistance_ohm == pytest.approx(base["drive"]["resistance_ohm"]["value"])
    assert d.rotor_inertia == pytest.approx(base["drive"]["rotor_inertia"]["value"])
    assert fam.leg_at(1.0).body_kg == pytest.approx(base["leg"]["body_kg"]["value"])
    assert all(c.kind == "affine" for c in fam.curves.values())


def test_crouch_heat_lower_bound(r100):
    fam, task = r100
    lo = crouch_heat_lower(fam, 0.8, 1.4, task["crouch_time_s"])
    for x in (0.8, 1.1, 1.4):
        exact = crouch(fam.leg_at(x), fam.drive_at(x), fam.ratio, task["crouch_time_s"])["copper_j"]
        assert lo <= exact * (1 + 1e-9)


def test_relaxation_bounds_fixed_shapes_and_is_tight_on_a_point(r100):
    fam, task = r100
    k, n = 12, 100
    p = ShapeProblem(fam, k)
    p.energy.value = task["usable_battery_j"] / n
    for xl, xu in ((1.0, 1.0), (0.9, 1.3)):
        p.heat.value = fam.curves["copper"](xu) * COPPER_J_PER_KG_K * task["allowed_winding_rise_k"] / n - crouch_heat_lower(fam, xl, xu, 2.0)
        p.set_interval(xl, xu, np.zeros(k + 1), p.no_load.copy())
        lo, hi = p.node_bounds(np.zeros(k + 1), p.no_load.copy(), 1, 0.0)
        p.floor.value = 0.0
        assert p.solve(p.main) == "optimal"
        for x in {xl, xu, 0.5 * (xl + xu)}:
            assert p.main.value >= rise_at(fam, task, x, n, k) * (1 - 1e-6)
        if xl == xu:
            assert p.main.value <= rise_at(fam, task, xl, n, k) * 1.02  # only the chord of sqrt(b) is relaxed


def test_branch_and_bound_certifies_the_stack_length(r100):
    fam, task = r100
    s = certify_shape(fam, 100, task, 12, max_nodes=40)
    assert s.gap <= 1e-2
    assert fam.lo <= s.x_best <= fam.hi
    for x in np.linspace(fam.lo, fam.hi, 4):
        assert rise_at(fam, task, x, 100, 12) <= s.bound * (1 + 1e-6)


def test_tube_family_curvature():
    fam, _ = family_from_config(tomllib.loads((ROOT / "configs/shape_tube_layers.toml").read_text(encoding="utf-8")), ROOT)
    assert fam.curves["kt"].kind == "concave" and fam.curves["r"].kind == "convex" and fam.curves["copper"].kind == "convex"
    assert fam.drive_at(5.0).kt == pytest.approx(1.18313, rel=1e-5)
