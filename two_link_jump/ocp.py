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
        self.b_lo = cp.Parameter(k + 1, nonneg=True)  # valid for pushes above apex_floor
        self.apex_floor = cp.Parameter()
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
        cons = [b[0] == 0, b >= self.b_lo, b <= self.b_hi, tau >= 0, ground >= 0, cp.abs(i) <= d.current_limit_a]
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
        cons.append(self.apex >= self.apex_floor)
        self.main = cp.Problem(cp.Maximize(self.apex), cons)
        self.tighten = cp.Problem(cp.Maximize(self.weight @ b), cons)
        self.tighten_low = cp.Problem(cp.Minimize(self.weight @ b), cons)

    def set_outer(self, b_lo: np.ndarray, b_hi: np.ndarray) -> None:
        """Chord of sqrt between b_lo and b_hi: below sqrt on that interval, so the voltage limit is relaxed."""
        emf = self.d.ke * self.c.g_node
        rl, rh = np.sqrt(b_lo), np.sqrt(b_hi)
        k = np.where(rl + rh > 0, 1 / np.maximum(rl + rh, 1e-300), 0.0)
        self.b_lo.value, self.b_hi.value = b_lo, b_hi
        self.v0.value = emf * (rl - b_lo * k)
        self.v1.value = emf * k

    def set_inner(self, b_ref: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> None:
        emf = self.d.ke * self.c.g_node
        r = np.sqrt(np.maximum(b_ref, 1e-9 * b_hi.max()))
        self.b_lo.value, self.b_hi.value = b_lo, b_hi
        self.v0.value = emf * r / 2
        self.v1.value = emf / (2 * r)

    def solve(self):
        try:
            self.main.solve(**SOLVER)
        except cp.SolverError:
            return None, float("nan"), "solver_error"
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


def _node_bounds(p: PushProblem, problem: cp.Problem, old: np.ndarray, pick) -> np.ndarray:
    """Optimise each node's b under the current relaxation; a failed solve keeps the old, still valid value."""
    new = old.copy()
    for j in range(1, old.size):
        p.weight.value = np.eye(1, old.size, j).ravel()
        try:
            problem.solve(**SOLVER)
        except cp.SolverError:
            continue
        if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            raise Infeasible(f"relaxation {problem.status} at node {j}: no push meets the constraints")
        if problem.status == cp.OPTIMAL:
            new[j] = pick(old[j], max(p.scale * p.unit.value[j], 0.0))
    return new


def certify(c: Coefficients, d: Drive, heat_budget_j: float = math.inf, energy_budget_j: float = math.inf,
            tighten_rounds: int = 2, inner_iterations: int = 20, target_gap: float = 1e-3) -> Certificate:
    """Highest apex with push copper heat <= heat_budget_j and battery energy <= energy_budget_j."""
    if heat_budget_j <= 0 or energy_budget_j <= 0:
        raise Infeasible("budget left for the push is not positive")
    p = PushProblem(c, d, math.isfinite(heat_budget_j), math.isfinite(energy_budget_j))
    p.heat_budget.value = heat_budget_j if math.isfinite(heat_budget_j) else 0.0
    p.energy_budget.value = energy_budget_j if math.isfinite(energy_budget_j) else 0.0
    p.apex_floor.value = 0.0
    loosen = lambda old, v: min(old, v * (1 + 1e-7) + 1e-12)  # solver slack keeps the bound valid
    raise_lo = lambda old, v: max(old, v * (1 - 1e-7) - 1e-12)
    lo, hi = np.zeros(len(c.g_node)), _no_load(c, d)
    history = [hi]
    for _ in range(tighten_rounds):  # each node's largest b under the relaxation is a valid new b_hi
        p.set_outer(lo, hi)
        hi = _node_bounds(p, p.tighten, hi, loosen)
        history.append(hi)
    for hi in reversed(history):  # a badly conditioned tightened relaxation falls back to a looser one
        p.set_outer(lo, hi)
        b_out, bound, status = p.solve()
        if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            raise Infeasible(f"relaxation {status}: no push meets the constraints")
        if status == cp.OPTIMAL:
            break
    else:
        raise RuntimeError(f"relaxation {status}: no bound")
    # Inner budgets a hair below the true ones so solver tolerance cannot push the verified push over them.
    p.heat_budget.value *= 1 - 1e-5
    p.energy_budget.value *= 1 - 1e-5
    budgets = p.heat_budget.value, p.energy_budget.value

    def improve(ref, best):
        p.heat_budget.value, p.energy_budget.value = budgets
        for _ in range(inner_iterations):
            p.set_inner(ref, lo, hi)
            b_in, _, status = p.solve()
            if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                break
            checked = evaluate(c, d, b_in)  # accuracy flag does not matter: the push is checked exactly
            over = checked["copper_j"] > heat_budget_j or checked["battery_j"] > energy_budget_j
            if not checked["feasible"] or over:
                break
            if best is not None and checked["apex_m"] <= best[0] * (1 + 1e-7):
                break
            best, ref = (checked["apex_m"], checked), b_in
        return best

    p.apex_floor.value = 0.0
    best = None
    # The tangent at the relaxed push can be infeasible (tiny b gives near-vertical tangents); slower starts are tried next.
    for start in (b_out, np.maximum(b_out, 1e-2 * b_out.max()), 0.7 * b_out, 0.3 * b_out):
        best = improve(start, None)
        if best is not None:
            break
    if best is None:
        raise RuntimeError("inner restriction infeasible from the relaxed solution")
    for _ in range(tighten_rounds):  # bound tightening among pushes that beat the incumbent
        if (bound - best[0]) / best[0] <= target_gap:
            break
        p.heat_budget.value, p.energy_budget.value = (x / (1 - 1e-5) for x in budgets)
        p.apex_floor.value = best[0]
        p.set_outer(lo, hi)
        new_lo = _node_bounds(p, p.tighten_low, lo, raise_lo)
        p.set_outer(new_lo, hi)
        new_hi = _node_bounds(p, p.tighten, hi, loosen)
        p.set_outer(new_lo, new_hi)
        b_new, value, status = p.solve()
        if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            bound = best[0]  # nothing beats the incumbent
            break
        if status != cp.OPTIMAL:
            break  # keep the last valid bound
        lo, hi, bound = new_lo, new_hi, min(bound, max(best[0], value))
        p.apex_floor.value = 0.0
        best = improve(b_new, best)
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
