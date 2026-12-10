import math

import pytest

from two_link_jump.cycle import COPPER_J_PER_KG_K, Adiabatic, best_for_count, crouch, heat_per_cycle_limit
from two_link_jump.model import G, potential
from two_link_jump.thermal import TwoNode, jump_count


def test_slow_crouch_current_matches_static_hold(leg, drive):
    # Nearly static: braking motor torque = gravity torque * eta / N at the deepest point.
    slow = crouch(leg, drive, 16.0, 200.0, samples=400)
    h = 1e-5
    hold = (potential(leg, h) - potential(leg, -h)) / (2 * h) * drive.efficiency / 16.0 / drive.kt
    assert slow["peak_current_a"] == pytest.approx(hold, rel=2e-2)


def test_adiabatic_budget_is_heat_capacity_over_count():
    assert heat_per_cycle_limit(Adiabatic(0.1), 4, 3.0, 20.0) == pytest.approx(0.1 * COPPER_J_PER_KG_K * 20 / 4)


def test_two_node_budget_is_the_largest_heat_with_enough_jumps():
    net = TwoNode(60.0, 300.0, 0.5, 1.5)
    q = heat_per_cycle_limit(net, 50, 3.0, 20.0)
    assert jump_count(net, q, 3.0, 20.0) >= 50 > jump_count(net, q * 1.001, 3.0, 20.0)


def test_more_jumps_lower_the_apex(leg, drive):
    run = lambda n: best_for_count(leg, drive, 16.0, n, Adiabatic(0.15), 2.0, 20.0, 6.4e5, 20)
    few, many = run(10), run(60)
    assert many.certificate.achieved < few.certificate.achieved
    assert many.certificate.push["copper_j"] + many.crouch["copper_j"] <= 0.15 * COPPER_J_PER_KG_K * 20 / 60 * (1 + 1e-6)
    assert few.period_s == pytest.approx(2.0 + few.certificate.push["push_time_s"] + 2 * few.certificate.push["takeoff_com_speed_m_s"] / G)


def test_crouch_on_stop_costs_nothing_and_jumps_no_lower(leg, drive):
    run = lambda stop: best_for_count(leg, drive, 16.0, 60, Adiabatic(0.15), 2.0, 20.0, 6.4e5, 20, stop)
    held, rest = run(False), run(True)
    assert rest.crouch["copper_j"] == 0.0 and rest.heat_budget_j > held.heat_budget_j
    assert rest.certificate.achieved >= held.certificate.achieved * (1 - 1e-6)
