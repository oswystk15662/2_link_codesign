"""One jump cycle as in 4_link_codesign: stand at the take-off posture, crouch
quasi-statically, push, fly, land in the take-off posture and start again at
once. Landing impact and recovery are not modelled (as in 4-link).

For a required number of jumps n the cycle's copper heat and battery energy
must fit n times into the thermal and battery budgets; the crouch part is
fixed, so the push gets what is left and its apex is maximised by certify().
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .model import G, Leg, coefficients, mass, potential, ratio_of
from .ocp import Certificate, Drive, Infeasible, certify
from .thermal import TwoNode, jump_count

COPPER_J_PER_KG_K = 385.0


@dataclass(frozen=True)
class Adiabatic:
    """Winding copper only, no cooling: the 4-link heat check."""

    copper_kg: float


def crouch(leg: Leg, d: Drive, ratio: float | None, duration_s: float, samples: int = 200) -> dict:
    """Half-cosine crouch from the take-off posture (s = S) to the crouch (s = 0), exact inverse dynamics."""
    S, g_of, h = leg.stroke_rad, ratio_of(leg, ratio), 1e-4
    t = (np.arange(samples) + 0.5) * duration_s / samples
    w = math.pi / duration_s
    s, sd, sdd = S * (1 + np.cos(w * t)) / 2, -S * w * np.sin(w * t) / 2, -S * w * w * np.cos(w * t) / 2
    m = np.array([mass(leg, x) for x in s])
    dm = np.array([(mass(leg, x + h) - mass(leg, x - h)) / (2 * h) for x in s])
    dV = np.array([(potential(leg, x + h) - potential(leg, x - h)) / (2 * h) for x in s])
    g = np.array([g_of(x) for x in s])
    dg = np.array([(g_of(x + h) - g_of(x - h)) / (2 * h) for x in s])
    tau = m * sdd + 0.5 * dm * sd**2 + dV
    eta = np.where(tau * sd >= 0, 1 / d.efficiency, d.efficiency)  # lowering: the load drives the transmission
    torque = tau * eta / g + d.rotor_inertia * (dg * sd**2 + g * sdd)
    i = torque / d.kt
    volt = d.ke * g * sd + d.resistance_ohm * i
    dt = duration_s / samples
    return {
        "feasible": bool(np.abs(i).max() <= d.current_limit_a and np.abs(volt).max() <= d.bus_voltage_v
                         and np.abs(g * sd).max() <= d.speed_limit),
        "copper_j": float((d.resistance_ohm * i**2).sum() * dt),
        "battery_j": float(np.maximum(volt * i, 0.0).sum() * dt),
        "peak_current_a": float(np.abs(i).max()),
        "motor_torque_nm": torque,  # per sample, for shape.crouch_heat_lower
    }


def heat_per_cycle_limit(thermal, jumps: int, period_s: float, allowed_rise_k: float) -> float:
    """Largest copper heat per cycle that still allows `jumps` cycles."""
    if isinstance(thermal, Adiabatic):
        return thermal.copper_kg * COPPER_J_PER_KG_K * allowed_rise_k / jumps
    lo, hi = 0.0, thermal.winding_j_per_k * allowed_rise_k  # one jump of hi already reaches the limit
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if jump_count(thermal, mid, period_s, allowed_rise_k) >= jumps else (lo, mid)
    return lo


@dataclass
class Result:
    jumps: int
    certificate: Certificate
    crouch: dict
    period_s: float
    heat_budget_j: float
    energy_budget_j: float


def best_for_count(leg: Leg, d: Drive, ratio: float | None, jumps: int, thermal: Adiabatic | TwoNode,
                   crouch_s: float, allowed_rise_k: float, usable_battery_j: float, intervals: int,
                   crouch_on_stop: bool = False) -> Result:
    # crouch_on_stop: the leg waits crouched on a mechanical stop with the motor off (user 2026-12-10); period unchanged
    down = dict(feasible=True, copper_j=0.0, battery_j=0.0, peak_current_a=0.0) if crouch_on_stop else crouch(leg, d, ratio, crouch_s)
    if not down.get("feasible"):
        raise Infeasible("crouch exceeds the motor limits")
    c = coefficients(leg, intervals, ratio)
    energy = usable_battery_j / jumps - down["battery_j"]
    period = crouch_s  # shortest possible cycle: conservative start for the two-node network
    for _ in range(10):  # the period depends on the push; iterate to a fixed point (one pass if adiabatic)
        heat = heat_per_cycle_limit(thermal, jumps, period, allowed_rise_k) - down["copper_j"]
        cert = certify(c, d, heat, energy)
        new = crouch_s + cert.push["push_time_s"] + 2 * cert.push["takeoff_com_speed_m_s"] / G
        if isinstance(thermal, Adiabatic) or abs(new - period) < 1e-3:
            period = new
            break
        period = new
    return Result(jumps, cert, down, period, heat, energy)
