"""Motor families with one continuous shape variable x, kept as grid maps (user 2026-12-10).

The models are the outer-rotor magnetic-circuit model of the conversation the user shared on
2026-12-10 (Kt = 3 kw N B1 rg l, R = 6 rho N^2 (2 l + l_end) / (kf Q As)) with all but one
variable fixed. Each quantity is sampled on a grid in x and kept as a piecewise-linear curve
whose shape (affine, convex, concave) is checked on the grid; shape.py relaxes it on that basis.

* r100_stack: x = stack length / the R100's (20 mm, MOTOR R100 ASSY.STEP stator). Kt, Ke ~ l;
  R and copper ~ 2 l + l_end; stator, magnets and rotor ring ~ l, the rest fixed; a fraction of
  the rotor inertia ~ l. x = 1 is the catalogue R100 of the base config.
* tube_layers: x = winding layers of the self-wound tubular motor (a partial last layer between
  integers). Grid = configs/linear_tube/L01..L12 written by scripts/tubular_motor.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
import tomllib
from typing import Callable

import numpy as np

from .cycle import Adiabatic
from .model import Leg
from .ocp import Drive


@dataclass(frozen=True)
class Curve:
    xs: np.ndarray
    ys: np.ndarray

    def __call__(self, x: float) -> float:
        return float(np.interp(x, self.xs, self.ys))

    def slopes(self) -> np.ndarray:
        return np.diff(self.ys) / np.diff(self.xs)

    @property
    def kind(self) -> str:
        d = self.slopes()
        scale = max(np.abs(d).max(), np.abs(self.ys).max() * 1e-9, 1e-300)
        if np.any(d < -1e-9 * scale):
            raise ValueError("curve decreases: interval bounds are taken at the ends")
        dd, tol = np.diff(d), 1e-7 * scale
        if np.all(np.abs(dd) <= tol):
            return "affine"
        if np.all(dd >= -tol):
            return "convex"
        if np.all(dd <= tol):
            return "concave"
        return "none"


@dataclass(frozen=True)
class Family:
    name: str
    ratio: float | None
    curves: dict  # mass (the body that changes), inertia (rotor), kt, ke, r, copper -> Curve
    leg_with_mass: Callable[[float], Leg]
    base_drive: Drive

    @property
    def lo(self) -> float:
        return float(self.curves["kt"].xs[0])

    @property
    def hi(self) -> float:
        return float(self.curves["kt"].xs[-1])

    def leg_at(self, x: float) -> Leg:
        return self.leg_with_mass(self.curves["mass"](x))

    def drive_at(self, x: float) -> Drive:
        c = self.curves
        return replace(self.base_drive, kt=c["kt"](x), ke=c["ke"](x), resistance_ohm=c["r"](x), rotor_inertia=c["inertia"](x))

    def thermal_at(self, x: float) -> Adiabatic:
        return Adiabatic(self.curves["copper"](x))


def r100_stack(leg: Leg, drive: Drive, ratio: float, thermal: Adiabatic, s: dict, points: int = 31) -> Family:
    xs = np.linspace(s["x_lo"], s["x_hi"], points)
    e, cu0, act, motor0 = s["end_winding_over_stack"], thermal.copper_kg, s["active_kg"], s["motor_kg"]
    turn = (2 * xs + e) / (2 + e)  # mean turn length relative to the R100's
    motor = (motor0 - act - cu0) + act * xs + cu0 * turn
    f = s["rotor_active_fraction"]
    curves = dict(mass=leg.body_kg - motor0 + motor, inertia=drive.rotor_inertia * (1 - f + f * xs),
                  kt=drive.kt * xs, ke=drive.ke * xs, r=drive.resistance_ohm * turn, copper=cu0 * turn)
    return Family("r100_stack", ratio, {k: Curve(xs, v) for k, v in curves.items()}, lambda m: replace(leg, body_kg=m), drive)


def tube_layers(grid_dir: Path, load) -> Family:
    """The grid configs must agree in everything but the coil (checked)."""
    rows = []
    for p in sorted(grid_dir.glob("L*.toml")):
        rows.append((int(re.fullmatch(r"L(\d+)", p.stem).group(1)), *load(tomllib.loads(p.read_text(encoding="utf-8")))))
    if len(rows) < 2:
        raise ValueError(f"{grid_dir}: need at least two L*.toml")
    _, leg0, d0, ratio, _, _ = rows[0]
    if ratio is not None or leg0.actuator is None:
        raise ValueError("tube_layers needs linear-motor configs")
    for _, leg, d, _, _, _ in rows:
        if replace(leg, actuator=replace(leg.actuator, upper_kg=0.0)) != replace(leg0, actuator=replace(leg0.actuator, upper_kg=0.0)):
            raise ValueError("grid configs differ in more than the coil side mass")
        if replace(d, kt=0.0, ke=0.0, resistance_ohm=0.0) != replace(d0, kt=0.0, ke=0.0, resistance_ohm=0.0):
            raise ValueError("grid configs differ in more than Kt, Ke, R")
    xs = np.array([r[0] for r in rows], dtype=float)
    col = lambda f: np.array([f(r) for r in rows], dtype=float)
    curves = dict(mass=col(lambda r: r[1].actuator.upper_kg), inertia=np.zeros_like(xs), kt=col(lambda r: r[2].kt),
                  ke=col(lambda r: r[2].ke), r=col(lambda r: r[2].resistance_ohm), copper=col(lambda r: r[4].copper_kg))
    return Family("tube_layers", None, {k: Curve(xs, v) for k, v in curves.items()},
                  lambda m: replace(leg0, actuator=replace(leg0.actuator, upper_kg=m)), d0)
