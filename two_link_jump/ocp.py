"""Highest push-off under per-jump heat and energy budgets, with a certified gap.

On interval k (constant acceleration a_k = (b_{k+1} - b_k) / 2 ds, b = sdot^2)
the knee torque, motor current, ground force and the mechanical part of the
battery energy are linear in b, and copper loss R i^2 dt is convex
(quad-over-sqrt), so the heat and energy budgets are convex constraints.
Only the back-EMF term Ke g sqrt(b) in the voltage limit is not convex.

* outer: sqrt(b) >= b / sqrt(b_hi) (chord, valid for 0 <= b <= b_hi) relaxes
  the voltage limit, so its optimum bounds every feasible push.
* inner: sqrt(b) <= tangent at b_ref restricts it, so its optimum is a
  feasible push. Iterating b_ref on the inner solution tightens it.

The gap between the two is the certificate. It holds for the discretised
problem (piecewise-constant acceleration on the given grid), not for the
continuous one; check the grid by refining it.

Motor units follow the motor coordinate: N m/A, V s/rad, rad/s, kg m^2 for a
rotary motor; N/A, V s/m, m/s and (unused, mover is a leg body) kg for a linear one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cvxpy as cp
import numpy as np

from .model import G, Coefficients

# Clarabel's 1e-8 default stalls at ~3e-8 residual on the tightened chords; 1e-7 is still far below the gaps reported.
SOLVER = dict(solver=cp.CLARABEL, tol_feas=1e-7, tol_gap_abs=1e-7, tol_gap_rel=1e-7)


@dataclass(frozen=True)
class Drive:
    efficiency: float  # transmission; the push keeps knee torque >= 0 (motoring)
    kt: float
    ke: float
    resistance_ohm: float  # lumped: V = Ke w + R i, copper loss R i^2
    current_limit_a: float
    bus_voltage_v: float
    speed_limit: float
    rotor_inertia: float


def _no_load(c: Coefficients, d: Drive) -> np.ndarray:
    w = min(d.bus_voltage_v / d.ke, d.speed_limit) / c.g_node
    bound = w * w
    bound[0] = 0.0
    return bound


class PushProblem:
    """One compiled problem; voltage form, b_hi and budgets enter as parameters."""

    def __init__(self, c: Coefficients, d: Drive, heat_limited: bool = True, energy_limited: bool = True):
        k = len(c.m)
        self.c, self.d = c, d
        self.scale = float(_no_load(c, d).max())  # solve in b / scale so every variable is O(1)
        self.unit = cp.Variable(k + 1)
        self.b = self.scale * self.unit
        self.v0 = cp.Parameter(k + 1)  # voltage form: R i + v0 + v1 * b <= V at both interval ends
        self.v1 = cp.Parameter(k + 1, nonneg=True)
        self.b_hi = cp.Parameter(k + 1, nonneg=True)
        self.weight = cp.Parameter(k + 1)  # for bound tightening
        self.heat_budget = cp.Parameter(nonneg=True)
        self.energy_budget = cp.Parameter(nonneg=True)
        b, ds = self.b, c.ds
        a = (b[1:] - b[:-1]) / (2 * ds)
        bm = (b[1:] + b[:-1]) / 2
        tau = cp.multiply(c.m, a) + cp.multiply(0.5 * c.dm, bm) + c.dV
        motor = cp.multiply(tau, 1 / (c.g * d.efficiency)) + d.rotor_inertia * (cp.multiply(c.dg, bm) + cp.multiply(c.g, a))
        i = motor / d.kt
        ground = cp.multiply(c.ddyc, bm) + cp.multiply(c.dyc, a) + G
        cons = [b[0] == 0, b >= 0, b <= self.b_hi, tau >= 0, ground >= 0, cp.abs(i) <= d.current_limit_a]
        for j in (slice(0, k), slice(1, k + 1)):
            cons.append(d.resistance_ohm * i + self.v0[j] + cp.multiply(self.v1[j], b[j]) <= d.bus_voltage_v)
        root = cp.Variable(k + 1, nonneg=True)  # = sqrt(b / scale) at the optimum, loss decreases in it
        cons += [root <= cp.sqrt(self.unit), root[0] == 0]  # pin the start: solver slack there inflates the first interval
        iu = i / d.current_limit_a
        size = 2 * ds * d.resistance_ohm * d.current_limit_a**2 / math.sqrt(self.scale)
        copper = [size * cp.quad_over_lin(iu[n], root[n] + root[n + 1]) for n in range(k)]
        emf = d.ke * c.g * ds  # Ke w i dt = Ke g i ds
        battery = [cp.pos(emf[n] * i[n] + copper[n]) for n in range(k)]  # no regeneration credit
        if heat_limited:  # only finite budgets enter; a huge placeholder would wreck the scaling
            cons.append(cp.sum(cp.hstack(copper)) <= self.heat_budget)
        if energy_limited:
            cons.append(cp.sum(cp.hstack(battery)) <= self.energy_budget)
        self.apex = c.yc_end + c.dyc_end**2 * b[k] / (2 * G)
        self.main = cp.Problem(cp.Maximize(self.apex), cons)
        self.tighten = cp.Problem(cp.Maximize(self.weight @ b), cons)

    def set_outer(self, b_hi: np.ndarray) -> None:
        emf = self.d.ke * self.c.g_node
        self.b_hi.value = b_hi
        self.v0.value = np.zeros_like(b_hi)
        self.v1.value = np.where(b_hi > 0, emf / np.sqrt(np.maximum(b_hi, 1e-300)), 0.0)

    def set_inner(self, b_ref: np.ndarray, b_hi: np.ndarray) -> None:
        emf = self.d.ke * self.c.g_node
        r = np.sqrt(np.maximum(b_ref, 1e-9 * b_hi.max()))
        self.b_hi.value = b_hi
        self.v0.value = emf * r / 2
        self.v1.value = emf / (2 * r)

    def solve(self):
        self.main.solve(**SOLVER)
        b = None if self.unit.value is None else np.maximum(self.scale * self.unit.value, 0.0)
        return b, (float("nan") if b is None else float(self.main.value)), self.main.status


@dataclass
class Certificate:
    bound: float  # apex height of the relaxation, >= every feasible push
    achieved: float  # apex height of an exactly verified push
    gap: float  # relative, >= 0 up to solver tolerance
    push: dict = field(repr=False)


class Infeasible(RuntimeError):
    pass


def certify(c: Coefficients, d: Drive, heat_budget_j: float = math.inf, energy_budget_j: float = math.inf,
            tighten_rounds: int = 2, inner_iterations: int = 20) -> Certificate:
    """Highest apex with push copper heat <= heat_budget_j and battery energy <= energy_budget_j."""
    if heat_budget_j <= 0 or energy_budget_j <= 0:
        raise Infeasible("budget left for the push is not positive")
    p = PushProblem(c, d, math.isfinite(heat_budget_j), math.isfinite(energy_budget_j))
    p.heat_budget.value = heat_budget_j if math.isfinite(heat_budget_j) else 0.0
    p.energy_budget.value = energy_budget_j if math.isfinite(energy_budget_j) else 0.0
    b_hi = _no_load(c, d)
    for _ in range(tighten_rounds):  # each node's largest b under the relaxation is a valid new b_hi
        p.set_outer(b_hi)
        new = b_hi.copy()
        for j in range(1, b_hi.size):
            p.weight.value = np.eye(1, b_hi.size, j).ravel()
            p.tighten.solve(**SOLVER)
            if p.tighten.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                raise Infeasible(f"relaxation {p.tighten.status} at node {j}: no push meets the constraints")
            if p.tighten.status != cp.OPTIMAL:
                continue  # keep the looser, still valid bound
            new[j] = min(b_hi[j], max(p.scale * p.unit.value[j], 0.0) * (1 + 1e-7) + 1e-12)  # solver slack
        b_hi = new
    p.set_outer(b_hi)
    b_out, bound, status = p.solve()
    if status != cp.OPTIMAL:
        raise Infeasible(f"relaxation {status}: no push meets the constraints")
    best, ref = None, b_out
    if math.isfinite(heat_budget_j):  # keep the verified push strictly inside the budgets despite solver tolerance
        p.heat_budget.value = heat_budget_j * (1 - 1e-5)
    if math.isfinite(energy_budget_j):
        p.energy_budget.value = energy_budget_j * (1 - 1e-5)
    for _ in range(inner_iterations):
        p.set_inner(ref, b_hi)
        b_in, _, status = p.solve()
        if status != cp.OPTIMAL:
            break
        checked = evaluate(c, d, b_in)
        over = checked["copper_j"] > heat_budget_j * (1 + 1e-6) or checked["battery_j"] > energy_budget_j * (1 + 1e-6)
        if not checked["feasible"] or over:
            raise RuntimeError(f"inner solution fails exact check: {checked['violations']}, over budget {over}")
        if best is None or checked["apex_m"] > best[0]:
            converged = best is not None and checked["apex_m"] - best[0] <= 1e-7 * checked["apex_m"]
            best = (checked["apex_m"], checked)
            if converged:
                break
        ref = b_in
    if best is None:
        raise RuntimeError("inner restriction infeasible from the relaxed solution")
    return Certificate(bound, best[0], (bound - best[0]) / best[0], best[1])


def evaluate(c: Coefficients, d: Drive, b: np.ndarray, tol: float = 1e-6) -> dict:
    """Exact check of one push (true sqrt, no relaxation) and its totals."""
    a = np.diff(b) / (2 * c.ds)
    bm = 0.5 * (b[1:] + b[:-1])
    root = np.sqrt(b)
    dt = 2 * c.ds / (root[1:] + root[:-1])
    tau = c.m * a + 0.5 * c.dm * bm + c.dV
    i = (tau / (c.g * d.efficiency) + d.rotor_inertia * (c.dg * bm + c.g * a)) / d.kt
    speed = np.maximum(c.g_node[1:] * root[1:], c.g_node[:-1] * root[:-1])
    volt = d.resistance_ohm * i + d.ke * speed
    ground = c.ddyc * bm + c.dyc * a + G
    copper = d.resistance_ohm * i**2 * dt
    battery = np.maximum(d.ke * c.g * i * c.ds + copper, 0.0)
    checks = {
        "knee_torque_min_nm": (tau.min(), tau.min() >= -tol),
        "current_use": (np.abs(i).max() / d.current_limit_a, np.abs(i).max() <= d.current_limit_a * (1 + tol)),
        "voltage_use": (volt.max() / d.bus_voltage_v, volt.max() <= d.bus_voltage_v * (1 + tol)),
        "speed_use": (speed.max() / d.speed_limit, speed.max() <= d.speed_limit * (1 + tol)),
        "ground_accel_min_m_s2": (ground.min(), ground.min() >= -tol),
    }
    return {
        "feasible": all(ok for _, ok in checks.values()),
        "violations": [k for k, (_, ok) in checks.items() if not ok],
        **{k: float(v) for k, (v, _) in checks.items()},
        "apex_m": float(c.yc_end + c.dyc_end**2 * b[-1] / (2 * G)),
        "apex_rise_from_crouch_m": float(c.yc_end + c.dyc_end**2 * b[-1] / (2 * G) - c.yc_start),
        "takeoff_com_speed_m_s": float(c.dyc_end * math.sqrt(b[-1])),
        "push_time_s": float(dt.sum()),
        "copper_j": float(copper.sum()),
        "battery_j": float(battery.sum()),
        "peak_current_a": float(np.abs(i).max()),
        "b": b.tolist(),
    }
