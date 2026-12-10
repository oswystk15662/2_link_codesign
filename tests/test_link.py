import dataclasses
import warnings

import numpy as np
import pytest

from two_link_jump.link import Domain, Material, PlateProblem, load_cases, mesh, plate_compliance, properties, thermal_resistance
from two_link_jump.model import mass, potential

warnings.filterwarnings("ignore", message="Solution may be inaccurate")
DOM = Domain(np.array([0.0, 0.0]), np.array([-0.07236, -0.18645]), 0.0295, 0.0195, np.array([-0.03618, -0.09323]), 0.0534, 0.0185)
AL = Material(2700.0, 70e9, 150.0, 900.0, 0.004)
PLA = Material(1240.0, 3.5e9, 0.13, 1800.0, 0.012)
TH = dict(h_conv=10.0, h_contact=2000.0)


def test_point_mass_on_the_thigh_at_the_hip_equals_one_on_the_slider(leg):
    extra, f = 0.5, leg.thigh_com_from_hip
    com = leg.thigh_kg * f / (leg.thigh_kg + extra)  # moves toward the hip
    inertia = leg.thigh_kg * leg.thigh_m**2 / 12 + leg.thigh_kg * ((f - com) * leg.thigh_m) ** 2 + extra * (com * leg.thigh_m) ** 2
    on_slider = dataclasses.replace(leg, body_kg=leg.body_kg + extra)
    on_thigh = dataclasses.replace(leg, thigh_kg=leg.thigh_kg + extra, thigh_com_from_hip=com, thigh_inertia_kg_m2=inertia)
    for s in (0.1, 0.6, 1.2):
        assert mass(on_thigh, s) == pytest.approx(mass(on_slider, s), rel=1e-6)
        assert potential(on_thigh, s) == pytest.approx(potential(on_slider, s), rel=1e-9)


def test_mesh_fills_the_domain():
    m, ms = mesh(DOM, 0.008), mesh(DOM, 0.008, stadium_only=True)
    length = np.linalg.norm(DOM.knee - DOM.hip)
    stadium = 2 * DOM.plate_radius * length + np.pi * DOM.plate_radius**2 - 2 * np.pi * DOM.bore_radius**2
    assert (ms.w_max @ ms.length) == pytest.approx(stadium, rel=0.03)  # polygonal boundary
    assert (m.w_max @ m.length) > (ms.w_max @ ms.length)
    assert len(m.hip_ring) >= 12 and len(m.knee_ring) >= 12 and len(m.seat_nodes) > 0


def test_plate_meets_its_targets_exactly_checked():
    m, ms = mesh(DOM, 0.008), mesh(DOM, 0.008, stadium_only=True)
    cases = [f * 30.0 for f in load_cases(m, DOM, (1.5, 0.7), 0.25)]
    c_ref = plate_compliance(ms, [f * 30.0 for f in load_cases(ms, DOM, (1.5, 0.7), 0.25)], PLA, ms.w_max)
    r_min = thermal_resistance(m, AL, TH, m.w_max)
    target = 2.0 * r_min
    w = PlateProblem(m, cases, AL, c_ref, TH, stress=100e6).solve(target)
    assert w is not None
    assert thermal_resistance(m, AL, TH, w) <= target * 1.01
    assert max(np.array(plate_compliance(m, cases, AL, w)) / np.array(c_ref)) <= 1.01
    full = properties(m, AL, m.w_max)["kg"]
    assert properties(m, AL, w)["kg"] < full


def test_pla_plate_barely_conducts():
    m = mesh(DOM, 0.008)
    assert thermal_resistance(m, PLA, TH, m.w_max) > 2 * thermal_resistance(m, AL, TH, m.w_max)
