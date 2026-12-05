import dataclasses
import math

import numpy as np
import pytest

from two_link_jump.model import coefficients
from two_link_jump.ocp import Infeasible, certify, evaluate


def test_certificate_brackets_a_verified_push(leg, drive):
    cert = certify(coefficients(leg, 20, 16.0), drive)
    assert cert.push["feasible"]
    assert -1e-6 <= cert.gap < 1e-2
    assert cert.push["voltage_use"] > 0.999  # unlimited budgets: the voltage limit binds


def test_heat_budget_binds_and_lowers_the_apex(leg, drive):
    c = coefficients(leg, 20, 16.0)
    free, tight = certify(c, drive), certify(c, drive, heat_budget_j=8.0)
    assert tight.push["copper_j"] <= 8.0 * (1 + 1e-6) and tight.push["copper_j"] > 0.99 * 8.0
    assert tight.achieved < free.achieved
    assert -1e-6 <= tight.gap < 1e-3


def test_relaxation_is_exact_when_voltage_is_slack(leg, drive):
    # A low current limit keeps the push far from the voltage limit, the only non-convex term.
    weak = dataclasses.replace(drive, current_limit_a=40.0)
    cert = certify(coefficients(leg, 20, 16.0), weak)
    assert cert.push["voltage_use"] < 0.9
    assert abs(cert.gap) < 1e-6
    assert cert.push["current_use"] > 0.999


def test_linear_actuator_push_is_certified(linear_leg, linear_drive):
    cert = certify(coefficients(linear_leg, 20), linear_drive)
    assert cert.push["feasible"] and -1e-6 <= cert.gap < 1e-2


def test_evaluate_flags_a_violation(leg, drive):
    c = coefficients(leg, 20, 16.0)
    b = certify(c, drive).push["b"]
    assert evaluate(c, drive, np.array(b) * 1.05)["violations"]


def test_too_heavy_body_is_reported_infeasible(leg, drive):
    heavy = dataclasses.replace(leg, body_kg=200.0)
    with pytest.raises(Infeasible, match="no push"):
        certify(coefficients(heavy, 10, 16.0), drive)
