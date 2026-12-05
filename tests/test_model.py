import math

import numpy as np

from two_link_jump.model import G, bodies, coefficients, com_height, mass, potential


def test_geometry_keeps_hip_on_rail_and_link_lengths(leg):
    for s in np.linspace(0, leg.stroke_rad, 7):
        phi = leg.crouch_knee_rad - s
        hip = bodies(leg, s)[0][1]
        assert abs(hip[0]) < 1e-12
        assert math.isclose(hip[1] ** 2, leg.thigh_m**2 + leg.shank_m**2 + 2 * leg.thigh_m * leg.shank_m * math.cos(phi), rel_tol=1e-12)


def test_reduced_equation_matches_power_balance(leg):
    # Prescribed s(t); d(T + V)/dt from body velocities must equal tau_s * sdot.
    S = leg.stroke_rad
    s_of = lambda t: S * (3 * t**2 - 2 * t**3)
    def energy(t, h=1e-6):
        e = 0.0
        for k in range(3):
            mk, p0, a0, ik = bodies(leg, s_of(t - h))[k]
            _, p1, a1, _ = bodies(leg, s_of(t + h))[k]
            v, w = (p1 - p0) / (2 * h), (a1 - a0) / (2 * h)
            e += 0.5 * mk * v @ v + 0.5 * ik * w * w
        return e + potential(leg, s_of(t))
    for t in (0.2, 0.5, 0.8):
        h = 1e-4
        s, sd, sdd = s_of(t), S * (6 * t - 6 * t**2), S * (6 - 12 * t)
        dm = (mass(leg, s + h) - mass(leg, s - h)) / (2 * h)
        dV = (potential(leg, s + h) - potential(leg, s - h)) / (2 * h)
        tau = mass(leg, s) * sdd + 0.5 * dm * sd**2 + dV
        power = (energy(t + 1e-3) - energy(t - 1e-3)) / 2e-3
        assert math.isclose(power, tau * sd, rel_tol=1e-4)


def test_coefficients_are_midpoint_values(leg):
    c = coefficients(leg, 8)
    s = 0.5 * (c.s[0] + c.s[1])
    assert math.isclose(c.m[0], mass(leg, s), rel_tol=1e-9)
    assert math.isclose(c.yc_end, com_height(leg, leg.stroke_rad), rel_tol=1e-12)
    assert c.dyc.min() > 0  # extending the knee raises the COM over the whole stroke
    assert c.dV[0] > 0 and math.isclose(c.dV[0], G * leg.total_kg * c.dyc[0], rel_tol=1e-6)
