import math

import pytest

from two_link_jump.thermal import TwoNode, jump_count


def single_node(cw, r):
    # Housing pinned to ambient: huge capacity, negligible resistance to ambient.
    return TwoNode(cw, 1e12, r, 1e-12)


def test_matches_single_node_closed_form():
    cw, r, q, period, rise = 50.0, 2.0, 5.0, 4.0, 2.0
    decay = math.exp(-period / (cw * r))
    # Winding rise right after jump n+1: (q / cw) (1 - decay^(n+1)) / (1 - decay)
    expected = next(n for n in range(10000) if q / cw * (1 - decay ** (n + 1)) / (1 - decay) > rise)
    assert jump_count(single_node(cw, r), q, period, rise) == expected


def test_unlimited_when_periodic_peak_stays_below():
    assert jump_count(single_node(50.0, 2.0), 1.0, 10.0, 3.0) == math.inf


def test_count_near_the_steady_threshold_terminates():
    # Bisection for a count past the steady state lands on the threshold heat; this used to raise.
    from two_link_jump.cycle import heat_per_cycle_limit
    net = TwoNode(38.5, 234.0, 0.32, 3.0)
    q = heat_per_cycle_limit(net, 10000, 2.6, 20.0)
    assert jump_count(net, q, 2.6, 20.0) >= 10000


def test_count_falls_as_heat_rises():
    net = TwoNode(60.0, 300.0, 0.5, 1.5)
    counts = [jump_count(net, q, 2.0, 5.0) for q in (8.0, 12.0, 16.0)]
    assert counts[0] > counts[1] > counts[2]
