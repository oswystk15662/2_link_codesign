"""Shape mode: the motor's shape x is a continuous design variable (user 2026-12-10).

uv run --locked python -m two_link_jump.shape CONFIG --jumps 1 100 [--ratios 4 5] [--intervals K] [--out DIR]

For one motor family (families.py), gear ratio and jump count: the highest flight rise
v^2 / 2g over x in [lo, hi] (= hip apex above its take-off height; the leg flies rigid, so this
does not move with the body's mass as the COM apex would), with a certified gap.

* bound: spatial branch and bound on x. On [xL, xU] each motor quantity phi(x) (mass of the body
  that changes, rotor inertia, Kt, Ke, R) is a variable in [phi(xL), phi(xU)] (all increase in x),
  tied to x by its grid-map envelope (exact on its convex/concave side, the secant on the other),
  and each product of phi with b = sdot^2 or with the current is replaced by its McCormick
  envelope. With the chord of sqrt(b) for the back-EMF (as ocp.py), copper loss with R(xL), and
  the heat budget at xU less a lower bound of the crouch heat, the SOCP's optimum bounds every
  push with x in the interval. Children inherit the parent's node bounds of b.
* incumbent: x* of the relaxation is fixed and certified by cycle.best_for_count (exact crouch,
  verified push).

The gap holds for the discretised problem and the grid-map motor model, not for a real motor.
Thermal: adiabatic copper (capacity copper(x)) only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import cvxpy as cp
import numpy as np
from tqdm import tqdm

from .cycle import COPPER_J_PER_KG_K, Adiabatic, Result, best_for_count, crouch
from .families import Family, r100_stack, tube_layers
from .model import G, coefficients
from .ocp import SOLVER, Infeasible

TAKE = ("mass", "inertia", "kt", "ke", "r")


class _Phi:
    """phi(x) / ref as a scalar variable in [lo, hi], tied to xh = (x - x_lo) / span by its envelope."""

    def __init__(self, curve, x0: float, span: float, xh):
        self.curve, self.x0, self.span = curve, x0, span
        self.ref = float(curve.ys.max())
        self.var, self.lo, self.hi = cp.Variable(), cp.Parameter(), cp.Parameter()
        self.s0, self.s1 = cp.Parameter(), cp.Parameter()  # secant on the interval
        k = self.curve.slopes() * span / self.ref  # segment lines in xh
        c = (self.curve.ys[:-1] - self.curve.slopes() * self.curve.xs[:-1] + self.curve.slopes() * x0) / self.ref
        self.cons = [self.var >= self.lo, self.var <= self.hi]
        kind = curve.kind
        if kind == "affine":
            self.cons.append(self.var == c[0] + k[0] * xh)
        elif kind == "convex":  # every segment line is below; the secant is above
            self.cons += [self.var >= c + k * xh, self.var <= self.s0 + self.s1 * xh]
        elif kind == "concave":
            self.cons += [self.var <= c + k * xh, self.var >= self.s0 + self.s1 * xh]

    def set(self, xl: float, xu: float) -> None:
        vl, vu = self.curve(xl) / self.ref, self.curve(xu) / self.ref
        hl, hu = (xl - self.x0) / self.span, (xu - self.x0) / self.span
        self.lo.value, self.hi.value = vl, vu
        self.s1.value = (vu - vl) / (hu - hl) if hu > hl else 0.0
        self.s0.value = vl - self.s1.value * hl


class _Product:
    """McCormick envelope of w = p * v with p in [p.lo, p.hi] and v in [vl, vu] (parameters or constants)."""

    def __init__(self, p: _Phi, v, n: int, vl=None, vu=None):
        self.w = cp.Variable(n)
        self.p, self.v = p, v
        self.vl = cp.Parameter(n) if vl is None else vl
        self.vu = cp.Parameter(n) if vu is None else vu
        self.c = [cp.Parameter(n) for _ in range(4)]  # constant terms p.lo*vl, p.hi*vu, p.hi*vl, p.lo*vu
        P, w = p.var, self.w
        self.cons = [w >= p.lo * v + P * self.vl - self.c[0], w >= p.hi * v + P * self.vu - self.c[1],
                     w <= p.hi * v + P * self.vl - self.c[2], w <= p.lo * v + P * self.vu - self.c[3]]

    def set(self, vl=None, vu=None) -> None:
        if vl is not None:
            self.vl.value, self.vu.value = vl, vu
        vl = self.vl.value if isinstance(self.vl, cp.Parameter) else self.vl
        vu = self.vu.value if isinstance(self.vu, cp.Parameter) else self.vu
        lo, hi = self.p.lo.value, self.p.hi.value
        n = self.w.shape[0]
        for par, val in zip(self.c, (lo * vl, hi * vu, hi * vl, lo * vu)):
            par.value = np.broadcast_to(val, (n,)).astype(float)


def _split(fam: Family, intervals: int):
    """Path coefficients as c0 + mu * c1 for the mass mu of the body that changes (all linear in mu)."""
    legs = fam.leg_with_mass(0.0), fam.leg_with_mass(1.0)
    c0, c1 = (coefficients(l, intervals, fam.ratio) for l in legs)
    m0, m1 = legs[0].total_kg, legs[1].total_kg
    moment = lambda c, m: (c.dyc * m, c.ddyc * m, c.dyc_end * m)
    p0, p1 = moment(c0, m0), moment(c1, m1)
    lin = {k: (getattr(c0, k), getattr(c1, k) - getattr(c0, k)) for k in ("m", "dm", "dV")}
    lin.update({k: (a, b - a) for k, a, b in zip(("dY", "ddY", "dY_end"), p0, p1)})
    lin["M"] = (m0, m1 - m0)
    return c0, lin


def _rise_factor(lin: dict, mu: float) -> float:
    """(dy_com/ds at take-off)^2 for body mass mu: rise = this * b_K / 2g."""
    (p0, p1), (m0, m1) = lin["dY_end"], lin["M"]
    return ((p0 + mu * p1) / (m0 + mu * m1)) ** 2


class ShapeProblem:
    def __init__(self, fam: Family, intervals: int, energy_limited: bool = True):
        k = intervals
        self.fam, self.k = fam, k
        c, lin = _split(fam, k)
        self.c, self.lin = c, lin
        d = fam.base_drive
        imax = d.current_limit_a
        self.rotary = fam.ratio is not None
        w = min(d.bus_voltage_v / fam.curves["ke"](fam.lo), d.speed_limit) / c.g_node
        self.no_load = w * w
        self.no_load[0] = 0.0
        self.scale = float(self.no_load.max())
        span = fam.hi - fam.lo
        self.xh = cp.Variable()
        self.xl, self.xu = cp.Parameter(), cp.Parameter()
        names = TAKE if self.rotary and fam.curves["inertia"].ys.max() > 0 else tuple(n for n in TAKE if n != "inertia")
        self.phi = {n: _Phi(fam.curves[n], fam.lo, span, self.xh) for n in names}
        u = cp.Variable(k + 1)
        self.u = u
        b, ds = self.scale * u, c.ds
        self.ulo, self.uhi = cp.Parameter(k + 1, nonneg=True), cp.Parameter(k + 1, nonneg=True)
        iu = cp.Variable(k)  # current / I_max
        node = lambda n: _Product(self.phi[n], u, k + 1)
        cur = lambda n: _Product(self.phi[n], iu, k, -np.ones(k), np.ones(k))
        self.node_products = {n: node(n) for n in ("mass", "ke") + (("inertia",) if "inertia" in names else ())}
        self.cur_products = {n: cur(n) for n in ("kt", "r", "ke")}
        cons = [self.xh >= self.xl, self.xh <= self.xu, u[0] == 0, u >= self.ulo, u <= self.uhi, cp.abs(iu) <= 1]
        for p in self.phi.values():
            cons += p.cons
        for p in (*self.node_products.values(), *self.cur_products.values()):
            cons += p.cons
        ref = {n: p.ref for n, p in self.phi.items()}
        a = (b[1:] - b[:-1]) / (2 * ds)
        bm = (b[1:] + b[:-1]) / 2
        mu = ref["mass"] * self.phi["mass"].var
        z = ref["mass"] * self.scale * self.node_products["mass"].w  # mu * b
        az, bmz = (z[1:] - z[:-1]) / (2 * ds), (z[1:] + z[:-1]) / 2
        (m0, m1), (dm0, dm1), (dV0, dV1) = lin["m"], lin["dm"], lin["dV"]
        tau = cp.multiply(m0, a) + cp.multiply(0.5 * dm0, bm) + dV0 + cp.multiply(m1, az) + cp.multiply(0.5 * dm1, bmz) + mu * dV1
        motor = cp.multiply(tau, 1 / (c.g * d.efficiency))
        if "inertia" in names:
            y = ref["inertia"] * self.scale * self.node_products["inertia"].w  # J * b
            motor = motor + cp.multiply(c.dg, (y[1:] + y[:-1]) / 2) + cp.multiply(c.g, (y[1:] - y[:-1]) / (2 * ds))
        cons.append(motor == ref["kt"] * imax * self.cur_products["kt"].w)
        (Y0, Y1), (YY0, YY1), (M0, M1) = lin["dY"], lin["ddY"], lin["M"]
        ground = cp.multiply(YY0, bm) + cp.multiply(Y0, a) + M0 * G + cp.multiply(YY1, bmz) + cp.multiply(Y1, az) + M1 * G * mu
        cons += [tau >= 0, ground >= 0]
        self.alpha, self.beta = cp.Parameter(k + 1, nonneg=True), cp.Parameter(k + 1, nonneg=True)  # chord of sqrt(b)
        ke_b = ref["ke"] * self.scale * self.node_products["ke"].w
        emf = cp.multiply(c.g_node, ref["ke"] * cp.multiply(self.alpha, self.phi["ke"].var) + cp.multiply(self.beta, ke_b))
        ri = ref["r"] * imax * self.cur_products["r"].w
        for j in (slice(0, k), slice(1, k + 1)):
            cons.append(ri + emf[j] <= d.bus_voltage_v)
        root = cp.Variable(k + 1, nonneg=True)
        cons += [root <= cp.sqrt(u), root[0] == 0]
        self.size = cp.Parameter(nonneg=True)  # 2 ds R(xL) I_max^2 / sqrt(scale)
        copper = [self.size * cp.quad_over_lin(iu[n], root[n] + root[n + 1]) for n in range(k)]
        kei = ref["ke"] * imax * self.cur_products["ke"].w
        battery = [cp.pos(c.g[n] * ds * kei[n] + copper[n]) for n in range(k)]
        self.heat, self.energy = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        cons.append(cp.sum(cp.hstack(copper)) <= self.heat)
        if energy_limited:
            cons.append(cp.sum(cp.hstack(battery)) <= self.energy)
        self.q = cp.Parameter(nonneg=True)
        self.rise = self.q * self.scale * u[k] / (2 * G)
        self.floor = cp.Parameter()
        cons.append(self.rise >= self.floor)
        self.weight = cp.Parameter(k + 1)
        self.main = cp.Problem(cp.Maximize(self.rise), cons)
        self.up = cp.Problem(cp.Maximize(self.weight @ u), cons)
        self.down = cp.Problem(cp.Minimize(self.weight @ u), cons)

    def set_interval(self, xl: float, xu: float, b_lo: np.ndarray, b_hi: np.ndarray) -> None:
        span = self.fam.hi - self.fam.lo
        self.xl.value, self.xu.value = (xl - self.fam.lo) / span, (xu - self.fam.lo) / span
        for p in self.phi.values():
            p.set(xl, xu)
        for p in self.cur_products.values():
            p.set()
        self.set_interval_bounds(b_lo, b_hi)
        d = self.fam.base_drive
        self.size.value = 2 * self.c.ds * self.fam.curves["r"](xl) * d.current_limit_a**2 / math.sqrt(self.scale)
        mus = [self.fam.curves["mass"](x) for x in (xl, xu)]
        self.q.value = max(_rise_factor(self.lin, m) for m in mus)  # monotone in mu

    def solve(self, problem: cp.Problem) -> str:
        try:
            problem.solve(**SOLVER)
        except cp.SolverError:
            return "solver_error"
        return problem.status

    def node_bounds(self, b_lo: np.ndarray, b_hi: np.ndarray, rounds: int, floor: float):
        """Largest (and, above floor, smallest) b of each node under the relaxation; a failed solve keeps the old value."""
        self.floor.value = floor
        for r in range(rounds):
            for problem, bnd, up in ((self.up, b_hi, True),) + (((self.down, b_lo, False),) if floor > 0 else ()):
                for j in range(1, self.k + 1):
                    self.weight.value = np.eye(1, self.k + 1, j).ravel()
                    status = self.solve(problem)
                    if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                        raise Infeasible(f"relaxation {status}")
                    if status == cp.OPTIMAL:
                        v = max(self.scale * self.u.value[j], 0.0)
                        bnd[j] = min(bnd[j], v * (1 + 1e-7) + 1e-12) if up else max(bnd[j], v * (1 - 1e-7) - 1e-12)
                self.set_interval_bounds(b_lo, b_hi)
        return b_lo, b_hi

    def set_interval_bounds(self, b_lo, b_hi) -> None:
        """Node bounds of b: McCormick ranges and the chord sqrt(b) >= alpha + beta b on [b_lo, b_hi]."""
        ul, uh = b_lo / self.scale, b_hi / self.scale
        self.ulo.value, self.uhi.value = ul, uh
        for p in self.node_products.values():
            p.set(ul, uh)
        rl, rh = np.sqrt(b_lo), np.sqrt(b_hi)
        s = rl + rh
        self.beta.value = np.where(s > 0, 1 / np.maximum(s, 1e-300), 0.0)
        self.alpha.value = np.where(s > 0, rl * rh / np.maximum(s, 1e-300), 0.0)


def crouch_heat_lower(fam: Family, xl: float, xu: float, duration_s: float) -> float:
    """Lower bound of the crouch copper heat for x in [xL, xU].

    Motor torque is monotone in the body mass (tau linear in it, tau * eta increasing) and linear in
    the rotor inertia, so per sample its range is spanned by the four corners; |i| >= dist(0, range) / Kt(xU).
    """
    c = fam.curves
    torques = []
    for mu in (c["mass"](xl), c["mass"](xu)):
        for j in (c["inertia"](xl), c["inertia"](xu)):
            d = replace(fam.base_drive, kt=1.0, resistance_ohm=0.0, ke=0.0, rotor_inertia=j)
            torques.append(crouch(fam.leg_with_mass(mu), d, fam.ratio, duration_s)["motor_torque_nm"])
    t = np.array(torques)
    lo, hi = t.min(0), t.max(0)
    dist = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    return float(c["r"](xl) * np.sum((dist / c["kt"](xu)) ** 2) * duration_s / dist.size)


@dataclass
class ShapeCertificate:
    bound: float  # flight rise of the relaxation, >= every feasible push for x in [lo, hi]
    achieved: float  # flight rise of a verified push at x_best
    gap: float
    x_best: float
    result: Result
    nodes: int
    open_intervals: int
    fallbacks: int  # child bounds that fell back to the parent's after a failed solve


def certify_shape(fam: Family, jumps: int, task: dict, intervals: int, crouch_on_stop: bool = False,
                  target_gap: float = 1e-3, max_nodes: int = 40, splits: int = 4, tighten_rounds: int = 1) -> ShapeCertificate:
    rise_k = task["allowed_winding_rise_k"]
    energy = task["usable_battery_j"] / jumps
    p = ShapeProblem(fam, intervals)
    p.energy.value = energy
    best, nodes, fallbacks = None, 0, 0

    def relax(xl, xu, lo, hi, parent_ub):
        nonlocal nodes, fallbacks
        nodes += 1
        heat = fam.curves["copper"](xu) * COPPER_J_PER_KG_K * rise_k / jumps
        if not crouch_on_stop:
            heat -= crouch_heat_lower(fam, xl, xu, task["crouch_time_s"])
        if heat <= 0:
            return None
        p.heat.value = heat
        p.set_interval(xl, xu, lo, hi)
        floor = best[0] if best else 0.0
        try:
            lo, hi = p.node_bounds(lo.copy(), hi.copy(), tighten_rounds, floor)
        except Infeasible:
            return None
        p.floor.value = floor
        status = p.solve(p.main)
        if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            return None
        if status != cp.OPTIMAL:
            fallbacks += 1
            return parent_ub, 0.5 * (xl + xu), lo, hi
        x = fam.lo + float(p.xh.value) * (fam.hi - fam.lo)
        return min(parent_ub, float(p.main.value)), min(max(x, xl), xu), lo, hi

    def incumbent(x):
        nonlocal best
        try:
            r = best_for_count(fam.leg_at(x), fam.drive_at(x), fam.ratio, jumps, fam.thermal_at(x), task["crouch_time_s"],
                               rise_k, task["usable_battery_j"], intervals, crouch_on_stop)
        except (Infeasible, RuntimeError):
            return
        v = r.certificate.push["takeoff_com_speed_m_s"] ** 2 / (2 * G)
        if best is None or v > best[0]:
            best = (v, x, r)

    heap = []

    def add(xl, xu, lo, hi, parent_ub):
        r = relax(xl, xu, lo, hi, parent_ub)
        if r is None:
            return
        ub, x, lo, hi = r
        incumbent(x)
        heapq.heappush(heap, (-ub, xl, xu, lo, hi))

    lo0, hi0 = np.zeros(intervals + 1), p.no_load.copy()
    edges = np.linspace(fam.lo, fam.hi, splits + 1)
    for xl, xu in zip(edges[:-1], edges[1:]):
        add(xl, xu, lo0, hi0, math.inf)
    while heap and nodes < max_nodes:
        ub, xl, xu, lo, hi = heap[0]
        if best is not None and -ub <= best[0] * (1 + target_gap):
            break
        heapq.heappop(heap)
        mid = 0.5 * (xl + xu)
        add(xl, mid, lo, hi, -ub)
        add(mid, xu, lo, hi, -ub)
    if best is None:
        if heap:
            raise RuntimeError("no verified push found")
        raise Infeasible("no shape in the range gives a push")
    bound = max(best[0], -heap[0][0]) if heap else best[0]
    return ShapeCertificate(bound, best[0], (bound - best[0]) / best[0], best[1], best[2], nodes, len(heap), fallbacks)


def family_from_config(cfg: dict, root: Path) -> tuple[Family, dict]:
    from .__main__ import load, values  # the CLI owns the config format
    shape = dict(cfg.pop("shape"))
    kind = shape.pop("family")
    if kind == "r100_stack":
        leg, drive, ratio, thermal, task = load(cfg)
        if not isinstance(thermal, Adiabatic):
            raise ValueError("shape mode handles adiabatic copper only")
        return r100_stack(leg, drive, ratio, thermal, values(shape, "shape")), task
    if kind == "tube_layers":
        return tube_layers(root / shape.pop("grid"), load), values(cfg["task"], "task")
    raise ValueError(f"unknown shape family {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--jumps", type=int, nargs="+", required=True)
    ap.add_argument("--ratios", type=float, nargs="+")
    ap.add_argument("--intervals", type=int, default=60)
    ap.add_argument("--max-nodes", type=int, default=40)
    ap.add_argument("--crouch-on-stop", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    raw = args.config.read_bytes()
    fam, task = family_from_config(tomllib.loads(raw.decode()), Path.cwd())
    if args.ratios and fam.ratio is None:
        raise SystemExit("--ratios applies to a rotary drive only")
    rows = []
    for ratio, jumps in tqdm([(r, n) for r in (args.ratios or [fam.ratio]) for n in args.jumps], desc="cases", unit="case"):
        f = replace(fam, ratio=ratio)
        row = {"ratio": ratio, "jumps": jumps}
        try:
            s = certify_shape(f, jumps, task, args.intervals, args.crouch_on_stop, max_nodes=args.max_nodes)
        except Infeasible as e:
            rows.append({**row, "status": f"infeasible: {e}"})
            continue
        except RuntimeError as e:
            rows.append({**row, "status": f"error: {e}"})
            continue
        push, d = s.result.certificate.push, f.drive_at(s.x_best)
        rows.append({**row, "status": "ok", "x_best": s.x_best, "rise_bound_m": s.bound, "rise_m": s.achieved, "relative_gap": s.gap,
                     "rise_from_crouch_m": push["apex_rise_from_crouch_m"], "kt": d.kt, "resistance_ohm": d.resistance_ohm,
                     "changing_body_kg": f.curves["mass"](s.x_best), "copper_kg": f.curves["copper"](s.x_best),
                     "heat_budget_use": push["copper_j"] / s.result.heat_budget_j, "voltage_use": push["voltage_use"],
                     "current_use": push["current_use"], "speed_use": push["speed_use"], "push_time_s": push["push_time_s"],
                     "nodes": s.nodes, "open_intervals": s.open_intervals, "fallbacks": s.fallbacks})
    summary = {"config": str(args.config), "config_sha256": hashlib.sha256(raw).hexdigest(), "family": fam.name,
               "x_range": [fam.lo, fam.hi], "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
               "intervals": args.intervals, "crouch_on_stop": args.crouch_on_stop, "rows": rows}
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(text + "\n")
        with open(args.out / "rows.csv", "w", newline="") as fh:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            csv.DictWriter(fh, keys).writeheader()
            csv.DictWriter(fh, keys).writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
