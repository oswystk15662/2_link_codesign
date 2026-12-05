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


def test_count_falls_as_heat_rises():
    net = TwoNode(60.0, 300.0, 0.5, 1.5)
    counts = [jump_count(net, q, 2.0, 5.0) for q in (8.0, 12.0, 16.0)]
    assert counts[0] > counts[1] > counts[2]
