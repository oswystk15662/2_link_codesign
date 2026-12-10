"""Planar two-link leg on a vertical hip rail, reduced to one coordinate.

Foot pinned at the origin until take-off, hip on the line x = 0, knee bends
forward. The path coordinate is knee extension s = phi0 - phi, so the knee
torque that extends the leg is the generalised force on s. Neither the rail
(horizontal force, hip moves vertically) nor the pinned foot does work.

The drive is either a rotary motor with a fixed ratio N (motor angle N s) or
a linear motor between a thigh pin and a shank pin (motor coordinate = pin
distance L(s)); its moving parts are bodies of the leg.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Actuator:
    """Linear motor along the line thigh pin A -> shank pin B; both halves pivot on their pins."""

    thigh_pin_from_knee_m: float  # A on the thigh axis
    shank_pin_from_knee_m: float  # B along the shank axis
    shank_pin_inside_m: float  # B offset toward the flexion (hip) side
    upper_kg: float  # coil side, centred on A
    upper_inertia_kg_m2: float  # about A
    lower_kg: float  # magnet rod side
    lower_com_from_shank_pin_m: float  # along B -> A
    lower_inertia_kg_m2: float  # about its centre of mass


@dataclass(frozen=True)
class Leg:
    thigh_m: float
    shank_m: float
    thigh_kg: float
    shank_kg: float
    body_kg: float  # point mass on the hip slider (does not rotate)
    thigh_com_from_hip: float  # fraction of thigh length
    shank_com_from_knee: float  # fraction of shank length
    crouch_knee_rad: float  # phi0, knee flexion at the start of the push
    takeoff_knee_rad: float  # knee flexion at take-off
    actuator: Actuator | None = None
    # Thigh as a designed link (link.py) instead of a uniform slender bar (user 2026-12-10):
    thigh_inertia_kg_m2: float | None = None  # about its centre; None: thigh_kg * thigh_m^2 / 12
    thigh_com_lateral_m: float = 0.0  # centre offset from the hip-knee line toward the foot side
    # sigma J_r N for a rotor carried by the thigh: its spin is N sdot + sigma * thigh rate, the
    # cross term sigma J_r N (thigh rate) sdot is added to m(s); the drive keeps J_r (N sdot)^2 / 2.
    thigh_rotor_coupling_kg_m2: float = 0.0

    @property
    def stroke_rad(self) -> float:
        return self.crouch_knee_rad - self.takeoff_knee_rad

    @property
    def total_kg(self) -> float:
        extra = 0.0 if self.actuator is None else self.actuator.upper_kg + self.actuator.lower_kg
        return self.body_kg + self.thigh_kg + self.shank_kg + extra


def _frame(leg: Leg, s: float):
    phi = leg.crouch_knee_rad - s
    l1, l2 = leg.thigh_m, leg.shank_m
    alpha = math.atan2(l1 * math.sin(phi), l2 + l1 * math.cos(phi))  # shank from vertical
    knee = np.array([l2 * math.sin(alpha), l2 * math.cos(alpha)])
    hip = np.array([0.0, l2 * math.cos(alpha) + l1 * math.cos(phi - alpha)])
    return phi, alpha, knee, hip


def pins(leg: Leg, s: float):
    _, _, knee, hip = _frame(leg, s)
    a = leg.actuator
    thigh_dir = (hip - knee) / leg.thigh_m
    shank_dir = -knee / leg.shank_m
    inside = np.array([-shank_dir[1], shank_dir[0]])
    if inside @ thigh_dir < 0:
        inside = -inside
    pin_a = knee + a.thigh_pin_from_knee_m * thigh_dir
    pin_b = knee + a.shank_pin_from_knee_m * shank_dir + a.shank_pin_inside_m * inside
    return pin_a, pin_b


def actuator_length(leg: Leg, s: float) -> float:
    pin_a, pin_b = pins(leg, s)
    return float(np.linalg.norm(pin_a - pin_b))


def bodies(leg: Leg, s: float):
    """Return [(mass, position, absolute angle, inertia about COM)] at path coordinate s."""
    phi, alpha, knee, hip = _frame(leg, s)
    l1, l2 = leg.thigh_m, leg.shank_m
    thigh_com = hip + leg.thigh_com_from_hip * (knee - hip)
    if leg.thigh_com_lateral_m:
        n = np.array([-(knee - hip)[1], (knee - hip)[0]]) / l1
        thigh_com = thigh_com + leg.thigh_com_lateral_m * (n if n @ -hip > 0 else -n)  # foot at the origin
    shank_com = knee * (1.0 - leg.shank_com_from_knee)
    out = [
        (leg.body_kg, hip, 0.0, 0.0),
        (leg.thigh_kg, thigh_com, alpha - phi, leg.thigh_kg * l1**2 / 12.0 if leg.thigh_inertia_kg_m2 is None else leg.thigh_inertia_kg_m2),
        (leg.shank_kg, shank_com, alpha, leg.shank_kg * l2**2 / 12.0),
    ]
    a = leg.actuator
    if a is not None:
        pin_a, pin_b = pins(leg, s)
        axis = (pin_a - pin_b) / np.linalg.norm(pin_a - pin_b)
        angle = math.atan2(axis[1], axis[0])
        out += [(a.upper_kg, pin_a, angle, a.upper_inertia_kg_m2),
                (a.lower_kg, pin_b + a.lower_com_from_shank_pin_m * axis, angle, a.lower_inertia_kg_m2)]
    return out


def _d(f, s: float, h: float):
    return (f(s + h) - f(s - h)) / (2.0 * h)


def mass(leg: Leg, s: float) -> float:
    """Generalised inertia m(s): T = m(s) sdot^2 / 2 (links, body, actuator halves; no rotor)."""
    h = 1e-6
    total = 0.0
    for k, (mk, _, _, ik) in enumerate(bodies(leg, s)):
        v = _d(lambda x: bodies(leg, x)[k][1], s, h)
        w = _d(lambda x: bodies(leg, x)[k][2], s, h)
        total += mk * float(v @ v) + ik * w * w
        if k == 1:  # thigh
            total += 2 * leg.thigh_rotor_coupling_kg_m2 * w
    return total


def potential(leg: Leg, s: float) -> float:
    return G * sum(mk * p[1] for mk, p, _, _ in bodies(leg, s))


def com_height(leg: Leg, s: float) -> float:
    return sum(mk * p[1] for mk, p, _, _ in bodies(leg, s)) / leg.total_kg


@dataclass(frozen=True)
class Coefficients:
    """Path coefficients on a uniform grid: nodes s_0..s_K and interval midpoints.

    g is the motor coordinate per unit s (N for a rotary drive, dL/ds for the
    linear motor), at midpoints (g, dg) and at nodes (g_node).
    """

    s: np.ndarray
    ds: float
    m: np.ndarray  # at midpoints
    dm: np.ndarray
    dV: np.ndarray
    dyc: np.ndarray  # dy_com/ds at midpoints
    ddyc: np.ndarray
    g: np.ndarray
    dg: np.ndarray
    g_node: np.ndarray
    yc_end: float
    dyc_end: float
    yc_start: float


def ratio_of(leg: Leg, ratio: float | None):
    """g(s): constant N for a rotary drive, dL/ds for the leg's linear motor."""
    if (ratio is None) == (leg.actuator is None):
        raise ValueError("give a gear ratio for a rotary drive, or a leg with a linear actuator, not both")
    if ratio is not None:
        return lambda s: ratio
    return lambda s: _d(lambda y: actuator_length(leg, y), s, 1e-6)


def coefficients(leg: Leg, intervals: int, ratio: float | None = None) -> Coefficients:
    s = np.linspace(0.0, leg.stroke_rad, intervals + 1)
    mid = 0.5 * (s[1:] + s[:-1])
    h = 1e-4
    g = ratio_of(leg, ratio)
    m = np.array([mass(leg, x) for x in mid])
    dm = np.array([_d(lambda y: mass(leg, y), x, h) for x in mid])
    dV = np.array([_d(lambda y: potential(leg, y), x, h) for x in mid])
    dyc = np.array([_d(lambda y: com_height(leg, y), x, h) for x in mid])
    ddyc = np.array([(com_height(leg, x + h) - 2 * com_height(leg, x) + com_height(leg, x - h)) / h**2 for x in mid])
    end = leg.stroke_rad
    return Coefficients(
        s, float(s[1] - s[0]), m, dm, dV, dyc, ddyc,
        np.array([g(x) for x in mid]), np.array([_d(g, x, h) for x in mid]), np.array([g(x) for x in s]),
        com_height(leg, end), _d(lambda y: com_height(leg, y), end, h), com_height(leg, 0.0),
    )
