"""Planar two-link leg on a vertical hip rail, reduced to one coordinate.

Foot pinned at the origin until take-off, hip on the line x = 0, knee bends
forward. The path coordinate is knee extension s = phi0 - phi, so the knee
torque that extends the leg is the generalised force on s. Neither the rail
(horizontal force, hip moves vertically) nor the pinned foot does work.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

G = 9.80665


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

    @property
    def stroke_rad(self) -> float:
        return self.crouch_knee_rad - self.takeoff_knee_rad

    @property
    def total_kg(self) -> float:
        return self.body_kg + self.thigh_kg + self.shank_kg


def bodies(leg: Leg, s: float):
    """Return [(mass, position, absolute angle, rod inertia about COM)] at path coordinate s."""
    phi = leg.crouch_knee_rad - s
    l1, l2 = leg.thigh_m, leg.shank_m
    alpha = math.atan2(l1 * math.sin(phi), l2 + l1 * math.cos(phi))  # shank from vertical
    knee = np.array([l2 * math.sin(alpha), l2 * math.cos(alpha)])
    hip = np.array([0.0, l2 * math.cos(alpha) + l1 * math.cos(phi - alpha)])
    thigh_com = hip + leg.thigh_com_from_hip * (knee - hip)
    shank_com = knee * (1.0 - leg.shank_com_from_knee)
    return [
        (leg.body_kg, hip, 0.0, 0.0),
        (leg.thigh_kg, thigh_com, alpha - phi, leg.thigh_kg * l1**2 / 12.0),
        (leg.shank_kg, shank_com, alpha, leg.shank_kg * l2**2 / 12.0),
    ]


def _d(f, s: float, h: float):
    return (f(s + h) - f(s - h)) / (2.0 * h)


def mass(leg: Leg, s: float) -> float:
    """Generalised inertia m(s): T = m(s) sdot^2 / 2 (links and body, no rotor)."""
    h = 1e-6
    total = 0.0
    for k, (mk, _, _, ik) in enumerate(bodies(leg, s)):
        v = _d(lambda x: bodies(leg, x)[k][1], s, h)
        w = _d(lambda x: bodies(leg, x)[k][2], s, h)
        total += mk * float(v @ v) + ik * w * w
    return total


def potential(leg: Leg, s: float) -> float:
    return G * sum(mk * p[1] for mk, p, _, _ in bodies(leg, s))


def com_height(leg: Leg, s: float) -> float:
    return sum(mk * p[1] for mk, p, _, _ in bodies(leg, s)) / leg.total_kg


@dataclass(frozen=True)
class Coefficients:
    """Path coefficients on a uniform grid: nodes s_0..s_K and interval midpoints."""

    s: np.ndarray
    ds: float
    m: np.ndarray  # at midpoints
    dm: np.ndarray
    dV: np.ndarray
    dyc: np.ndarray  # dy_com/ds at midpoints
    ddyc: np.ndarray
    yc_end: float
    dyc_end: float
    yc_start: float


def coefficients(leg: Leg, intervals: int) -> Coefficients:
    s = np.linspace(0.0, leg.stroke_rad, intervals + 1)
    mid = 0.5 * (s[1:] + s[:-1])
    h = 1e-4
    m = np.array([mass(leg, x) for x in mid])
    dm = np.array([_d(lambda y: mass(leg, y), x, h) for x in mid])
    dV = np.array([_d(lambda y: potential(leg, y), x, h) for x in mid])
    dyc = np.array([_d(lambda y: com_height(leg, y), x, h) for x in mid])
    ddyc = np.array([(com_height(leg, x + h) - 2 * com_height(leg, x) + com_height(leg, x - h)) / h**2 for x in mid])
    end = leg.stroke_rad
    return Coefficients(
        s, float(s[1] - s[0]), m, dm, dV, dyc, ddyc,
        com_height(leg, end), _d(lambda y: com_height(leg, y), end, h), com_height(leg, 0.0),
    )
