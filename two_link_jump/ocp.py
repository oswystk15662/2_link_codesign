"""Push-off as a convex programme in b = sdot^2, with a certified gap.

On interval k (constant acceleration a_k = (b_{k+1} - b_k) / 2 ds) the knee
torque, motor current, ground force and the mechanical part of the battery
energy are linear in b, and copper loss R i^2 dt is convex (quad-over-sqrt).
Only the back-EMF term Ke N sqrt(b) in the voltage limit is not convex.

* outer: sqrt(b) >= b / sqrt(b_hi) (chord, valid for 0 <= b <= b_hi) relaxes
  the voltage limit, so its optimum bounds every feasible push.
* inner: sqrt(b) <= tangent at b_ref restricts it, so its optimum is a
  feasible push. Iterating b_ref on the inner solution tightens it.

The gap between the two is the certificate. It holds for the discretised
problem (piecewise-constant acceleration on the given grid), not for the
continuous one; check the grid by refining it.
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
    ratio: float
    efficiency: float  # gear, motoring only (the push keeps knee torque >= 0)
    kt_nm_per_a: float
    ke_v_s_per_rad: float
    resistance_ohm: float  # lumped: V = Ke w + R i, copper loss R i^2
    current_limit_a: float
    bus_voltage_v: float
    speed_limit_rad_s: float
    rotor_inertia_kg_m2: float


@dataclass
class Push:
    b: np.ndarray
    objective: float
    status: str


class PushProblem:
    """One compiled problem; voltage form and b_hi enter as parameters."""

    def __init__(self, c: Coefficients, d: Drive, objective: str, target_apex_m: float | None = None):
        k = len(c.m)
        self.c, self.d, self.kind = c, d, objective
        w = min(d.bus_voltage_v / d.ke_v_s_per_rad, d.speed_limit_rad_s) / d.ratio
        self.scale = w * w  # solve in b / b_noload so every variable is O(1)
        self.unit = cp.Variable(k + 1)
        self.b = self.scale * self.unit
        self.v0 = cp.Parameter(k + 1)  # voltage form: R i + v0 + v1 * b <= V at both interval ends
        self.v1 = cp.Parameter(k + 1, nonneg=True)
        self.b_hi = cp.Parameter(k + 1, nonneg=True)
        self.weight = cp.Parameter(k + 1)  # for bound tightening
        b, ds = self.b, c.ds
        a = (b[1:] - b[:-1]) / (2 * ds)
        bm = (b[1:] + b[:-1]) / 2
        tau = cp.multiply(c.m, a) + cp.multiply(0.5 * c.dm, bm) + c.dV
        i = (tau / (d.ratio * d.efficiency) + d.rotor_inertia_kg_m2 * d.ratio * a) / d.kt_nm_per_a
        ground = cp.multiply(c.ddyc, bm) + cp.multiply(c.dyc, a) + G
        cons = [b[0] == 0, b >= 0, b <= self.b_hi, tau >= 0, ground >= 0, cp.abs(i) <= d.current_limit_a]
        for j in (slice(0, k), slice(1, k + 1)):
            cons.append(d.resistance_ohm * i + self.v0[j] + cp.multiply(self.v1[j], b[j]) <= d.bus_voltage_v)
        self.apex = c.yc_end + c.dyc_end**2 * b[k] / (2 * G)
        root = cp.Variable(k + 1, nonneg=True)  # = sqrt(b / scale) at the optimum, loss decreases in it
        cons.append(root <= cp.sqrt(self.unit))
        iu = i / d.current_limit_a
        size = 2 * ds * d.resistance_ohm * d.current_limit_a**2 / math.sqrt(self.scale)
        copper = [size * cp.quad_over_lin(iu[n], root[n] + root[n + 1]) for n in range(k)]
        emf = d.ke_v_s_per_rad * d.ratio * ds  # Ke w i dt = Ke N i ds
        battery = [cp.pos(emf * i[n] + copper[n]) for n in range(k)]  # no regeneration credit
        self.copper, self.battery = cp.sum(cp.hstack(copper)), cp.sum(cp.hstack(battery))
        goal = {"height": cp.Maximize(self.apex), "copper": cp.Minimize(self.copper), "battery": cp.Minimize(self.battery)}[objective]
        if objective != "height":
            cons.append(self.apex >= target_apex_m)
        self.main = cp.Problem(goal, cons)
        self.tighten = cp.Problem(cp.Maximize(self.weight @ b), cons)

    def no_load_bound(self) -> np.ndarray:
        bound = np.full(self.b.size, self.scale)
        bound[0] = 0.0
        return bound

    def set_outer(self, b_hi: np.ndarray) -> None:
        emf = self.d.ke_v_s_per_rad * self.d.ratio
        self.b_hi.value = b_hi
        self.v0.value = np.zeros_like(b_hi)
        self.v1.value = np.where(b_hi > 0, emf / np.sqrt(np.maximum(b_hi, 1e-300)), 0.0)

    def set_inner(self, b_ref: np.ndarray, b_hi: np.ndarray) -> None:
        emf = self.d.ke_v_s_per_rad * self.d.ratio
        r = np.sqrt(np.maximum(b_ref, 1e-9 * b_hi.max()))
        self.b_hi.value = b_hi
        self.v0.value = emf * r / 2
        self.v1.value = emf / (2 * r)

    def solve(self) -> Push:
        self.main.solve(**SOLVER)
        b = None if self.unit.value is None else np.maximum(self.scale * self.unit.value, 0.0)
        return Push(b, float("nan") if b is None else float(self.main.value), self.main.status)


@dataclass
class Certificate:
    objective: str
    bound: float  # from the relaxation: upper for height, lower for energy
    achieved: float  # from an exactly verified push
    gap: float  # relative, >= 0 up to solver tolerance
    push: dict = field(repr=False)


def certify(c: Coefficients, d: Drive, objective: str, target_apex_m: float | None = None,
            tighten_rounds: int = 2, inner_iterations: int = 20) -> Certificate:
    p = PushProblem(c, d, objective, target_apex_m)
    b_hi = p.no_load_bound()
    for _ in range(tighten_rounds):  # each node's largest b under the relaxation is a valid new b_hi
        p.set_outer(b_hi)
        new = b_hi.copy()
        for j in range(1, b_hi.size):
            p.weight.value = np.eye(1, b_hi.size, j).ravel()
            p.tighten.solve(**SOLVER)
            if p.tighten.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                raise RuntimeError(f"relaxation {p.tighten.status} at node {j}: no push meets the constraints")
            if p.tighten.status != cp.OPTIMAL:
                continue  # keep the looser, still valid bound
            new[j] = min(b_hi[j], max(p.scale * p.unit.value[j], 0.0) * (1 + 1e-7) + 1e-12)  # solver slack
        b_hi = new
    p.set_outer(b_hi)
    outer = p.solve()
    if outer.status != cp.OPTIMAL:
        raise RuntimeError(f"relaxation {outer.status}: no push meets the constraints")
    best, ref = None, outer.b
    for _ in range(inner_iterations):
        p.set_inner(ref, b_hi)
        inner = p.solve()
        if inner.status != cp.OPTIMAL:
            break
        checked = evaluate(c, d, inner.b)
        if not checked["feasible"]:
            raise RuntimeError(f"inner solution fails exact check: {checked['violations']}")
        value = checked["apex_m"] if objective == "height" else checked[f"{objective}_j"]
        better = best is None or (value > best[0] if objective == "height" else value < best[0])
        if better:
            converged = best is not None and abs(value - best[0]) <= 1e-7 * abs(value)
            best = (value, checked)
            if converged:
                break
        ref = inner.b
    if best is None:
        raise RuntimeError("inner restriction infeasible from the relaxed solution")
    gap = (outer.objective - best[0]) / abs(best[0]) * (1 if objective == "height" else -1)
    return Certificate(objective, outer.objective, best[0], gap, best[1])


def evaluate(c: Coefficients, d: Drive, b: np.ndarray, tol: float = 1e-6) -> dict:
    """Exact check of one push (true sqrt, no relaxation) and its totals."""
    a = np.diff(b) / (2 * c.ds)
    bm = 0.5 * (b[1:] + b[:-1])
    root = np.sqrt(b)
    dt = 2 * c.ds / (root[1:] + root[:-1])
    tau = c.m * a + 0.5 * c.dm * bm + c.dV
    i = (tau / (d.ratio * d.efficiency) + d.rotor_inertia_kg_m2 * d.ratio * a) / d.kt_nm_per_a
    volt = d.resistance_ohm * i + d.ke_v_s_per_rad * d.ratio * np.maximum(root[1:], root[:-1])
    ground = c.ddyc * bm + c.dyc * a + G
    copper = d.resistance_ohm * i**2 * dt
    battery = np.maximum(d.ke_v_s_per_rad * d.ratio * i * c.ds + copper, 0.0)
    checks = {
        "knee_torque_min_nm": (tau.min(), tau.min() >= -tol),
        "current_use": (np.abs(i).max() / d.current_limit_a, np.abs(i).max() <= d.current_limit_a * (1 + tol)),
        "voltage_use": (volt.max() / d.bus_voltage_v, volt.max() <= d.bus_voltage_v * (1 + tol)),
        "speed_use": (d.ratio * root.max() / d.speed_limit_rad_s, d.ratio * root.max() <= d.speed_limit_rad_s * (1 + tol)),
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
