import math

import numpy as np
import pytest

from two_link_jump.model import G, actuator_length, bodies, coefficients, com_height, mass, potential


def test_geometry_keeps_hip_on_rail_and_link_lengths(leg):
    for s in np.linspace(0, leg.stroke_rad, 7):
        phi = leg.crouch_knee_rad - s
        hip = bodies(leg, s)[0][1]
        assert abs(hip[0]) < 1e-12
        assert math.isclose(hip[1] ** 2, leg.thigh_m**2 + leg.shank_m**2 + 2 * leg.thigh_m * leg.shank_m * math.cos(phi), rel_tol=1e-12)


@pytest.mark.parametrize("name", ["leg", "linear_leg"])
def test_reduced_equation_matches_power_balance(name, request):
    leg = request.getfixturevalue(name)
    # Prescribed s(t); d(T + V)/dt from body velocities must equal tau_s * sdot.
    S = leg.stroke_rad
    s_of = lambda t: S * (3 * t**2 - 2 * t**3)
    def energy(t, h=1e-6):
        e = 0.0
        for k in range(len(bodies(leg, 0.0))):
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
    c = coefficients(leg, 8, 16.0)
    s = 0.5 * (c.s[0] + c.s[1])
    assert math.isclose(c.m[0], mass(leg, s), rel_tol=1e-9)
    assert math.isclose(c.yc_end, com_height(leg, leg.stroke_rad), rel_tol=1e-12)
    assert c.dyc.min() > 0  # extending the knee raises the COM over the whole stroke
    assert c.dV[0] > 0 and math.isclose(c.dV[0], G * leg.total_kg * c.dyc[0], rel_tol=1e-6)


def test_actuator_length_matches_the_cad(linear_leg):
    # all.STEP: knee flexion 1.1426 rad, pin distance 157.43 mm; stroke 128.4-185.5 mm
    s = linear_leg.crouch_knee_rad - 1.14255
    assert actuator_length(linear_leg, s) == pytest.approx(0.15743, abs=2e-4)
    lengths = [actuator_length(linear_leg, x) for x in np.linspace(0, linear_leg.stroke_rad, 9)]
    assert 0.1284 < min(lengths) and max(lengths) < 0.1855
    assert all(b > a for a, b in zip(lengths, lengths[1:]))  # extending the knee extends the motor


def test_ratio_and_actuator_are_exclusive(leg, linear_leg):
    with pytest.raises(ValueError):
        coefficients(leg, 4)
    with pytest.raises(ValueError):
        coefficients(linear_leg, 4, 16.0)
