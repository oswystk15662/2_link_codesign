import dataclasses

import pytest

from two_link_jump.model import coefficients
from two_link_jump.ocp import certify, evaluate


@pytest.mark.parametrize("objective,target", [("height", None), ("copper", 0.75), ("battery", 0.75)])
def test_certificate_brackets_a_verified_push(leg, drive, objective, target):
    c = coefficients(leg, 20)
    cert = certify(c, drive, objective, target)
    assert cert.push["feasible"]
    assert -1e-6 <= cert.gap < 1e-2
    if target is not None:
        assert cert.push["apex_m"] >= target - 1e-6


def test_relaxation_is_exact_when_voltage_is_slack(leg, drive):
    # A low current limit keeps the push far from the voltage limit, the only non-convex term.
    weak = dataclasses.replace(drive, current_limit_a=40.0)
    cert = certify(coefficients(leg, 20), weak, "height")
    assert cert.push["voltage_use"] < 0.9
    assert abs(cert.gap) < 1e-6
    assert cert.push["current_use"] > 0.999  # current limit is then what binds


def test_voltage_binds_at_max_height(leg, drive):
    cert = certify(coefficients(leg, 20), drive, "height")
    assert cert.push["voltage_use"] > 0.999


def test_evaluate_flags_a_violation(leg, drive):
    c = coefficients(leg, 20)
    b = certify(c, drive, "height").push["b"]
    import numpy as np
    assert evaluate(c, drive, np.array(b) * 1.05)["violations"]


def test_too_heavy_body_is_reported_infeasible(leg, drive):
    heavy = dataclasses.replace(leg, body_kg=200.0)
    with pytest.raises(RuntimeError, match="no push"):
        certify(coefficients(heavy, 10), drive, "height")
