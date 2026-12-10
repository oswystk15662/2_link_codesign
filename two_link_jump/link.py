"""Thigh plate as a heat-sinking link, designed by one SOCP on a fixed ground structure (user 2026-12-10).

Design domain (configs/thigh_link.toml, from all.STEP): the region the current thigh plates occupy
(points within plate_radius of the hip-knee segment) together with the seat of the R100, which sits
between the two plates at the thigh midpoint; the hip and knee bearing bores are holes. The domain is
meshed with triangles of side ~h; bars in a land around the bores and in the seat flange are kept
solid (the conversation's preserved region), every other mesh edge is a candidate bar of in-plane width w_i in
[0, w_max_i] (w_max_i shares the adjacent triangles' area, so a full fill is the solid plate) through
the plate thickness T. Mass, inertia, axial stiffness E T w / l, conduction k T w / l and face
convection h w l are all linear in w, so

  min  plate mass
  s.t. per load case: min_{B q = f} sum q_i^2 l_i / (E T w_i) <= C_ref   (compliance, Castigliano)
       min over heat flows of the dissipation  <= Q^2 R_target          (Thomson: = Q^2 R_eff)
       |q_i| <= sigma_allow T w_i for those equilibrium forces            (strength, lower-bound theorem)

is an SOCP (rotated cones). C_ref is the compliance of the current CAD plate (PLA, the stadium
filled solid) in the same model under the same loads (scaled to the design knee torque).
Thermal path: R100 back housing -> contact (h_contact over the seat) -> plate -> both faces to air
(h_conv; one face only where the R100 covers the plate). Buckling and fatigue are not checked; the
strength bound is a collapse bound for a ductile plate (aluminium), not first yield. The optimum
is global for this ground structure only; compare two mesh sizes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cvxpy as cp
import numpy as np
from scipy.spatial import Delaunay

from .ocp import SOLVER


@dataclass(frozen=True)
class Domain:
    hip: np.ndarray  # (x, z) m, all.STEP frame
    knee: np.ndarray
    plate_radius: float  # stadium half-width (current plate outline)
    bore_radius: float  # bearing bores at hip and knee
    seat: np.ndarray  # R100 axis
    seat_radius: float  # back housing outer radius: contact disk
    seat_inner: float  # housing hub radius: no contact inside
    bearing_land: float = 0.0  # solid ring kept around each bore (non-design)
    seat_flange: float = 0.0  # solid ring kept inside the seat rim, where the housing bolts on (non-design)

    def _seg_dist(self, p):
        d = self.knee - self.hip
        t = np.clip(((p - self.hip) @ d) / (d @ d), 0, 1)
        return np.linalg.norm(p - (self.hip + t[:, None] * d), axis=1)

    def inside(self, p, stadium_only=False):
        ok = self._seg_dist(p) <= self.plate_radius + 1e-9
        if not stadium_only:
            ok |= np.linalg.norm(p - self.seat, axis=1) <= self.seat_radius + 1e-9
        for c in (self.hip, self.knee):
            ok &= np.linalg.norm(p - c, axis=1) >= self.bore_radius - 1e-9
        return ok


@dataclass
class Mesh:
    nodes: np.ndarray  # (n, 2) m
    bars: np.ndarray  # (m, 2) node indices
    length: np.ndarray
    w_max: np.ndarray
    hip_ring: np.ndarray  # node indices on the hip bore
    knee_ring: np.ndarray
    seat_nodes: np.ndarray  # contact with the housing
    preserve: np.ndarray  # bars kept at full width (bearing lands, seat flange)
    covered: np.ndarray  # nodes under the R100 (hub included): their inner face does not see air


def mesh(dom: Domain, h: float, stadium_only: bool = False) -> Mesh:
    """Triangular lattice of side h inside the domain plus boundary points; Delaunay; triangles kept by centroid."""
    lo = np.minimum(dom.hip, dom.knee) - max(dom.plate_radius, dom.seat_radius) - h
    hi = np.maximum(dom.hip, dom.knee) + max(dom.plate_radius, dom.seat_radius) + h
    ys = np.arange(lo[1], hi[1], h * math.sqrt(3) / 2)
    pts = [np.column_stack([np.arange(lo[0] + (i % 2) * h / 2, hi[0], h), np.full(len(np.arange(lo[0] + (i % 2) * h / 2, hi[0], h)), y)])
           for i, y in enumerate(ys)]
    grid = np.vstack(pts)
    rings = []
    for c in (dom.hip, dom.knee):  # bore circles and the stadium ends/sides at spacing h
        k = max(12, int(2 * math.pi * dom.bore_radius / h))
        t = 2 * math.pi * np.arange(k) / k
        rings.append(c + dom.bore_radius * np.column_stack([np.cos(t), np.sin(t)]))
    edge = []
    d = (dom.knee - dom.hip) / np.linalg.norm(dom.knee - dom.hip)
    nrm = np.array([-d[1], d[0]])
    for s in np.arange(0, np.linalg.norm(dom.knee - dom.hip) + 1e-12, h):
        edge += [dom.hip + s * d + dom.plate_radius * nrm, dom.hip + s * d - dom.plate_radius * nrm]
    for c in (dom.hip, dom.knee):
        k = max(12, int(2 * math.pi * dom.plate_radius / h))
        t = 2 * math.pi * np.arange(k) / k
        edge += list(c + dom.plate_radius * np.column_stack([np.cos(t), np.sin(t)]))
    if not stadium_only:
        k = max(24, int(2 * math.pi * dom.seat_radius / h))
        t = 2 * math.pi * np.arange(k) / k
        edge += list(dom.seat + dom.seat_radius * np.column_stack([np.cos(t), np.sin(t)]))
    edge = np.array(edge)
    bnd = np.vstack(rings + [edge[dom.inside(edge, stadium_only)]])
    grid = grid[dom.inside(grid, stadium_only)]
    near = np.min(np.linalg.norm(grid[:, None] - bnd[None], axis=2), axis=1)
    pts = np.unique(np.round(np.vstack([bnd, grid[near > 0.4 * h]]), 9), axis=0)
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(1)
    tri = tri[dom.inside(cen, stadium_only)]
    used = np.unique(tri)
    remap = -np.ones(len(pts), dtype=int)
    remap[used] = np.arange(len(used))
    pts, tri = pts[used], remap[tri]
    u, v = pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1)
    bars, inv = np.unique(e, axis=0, return_inverse=True)
    trib = np.bincount(inv.ravel(), weights=np.tile(area / 3, 3), minlength=len(bars))
    length = np.linalg.norm(pts[bars[:, 1]] - pts[bars[:, 0]], axis=1)
    ring = lambda c: np.where(np.abs(np.linalg.norm(pts - c, axis=1) - dom.bore_radius) < 1e-6)[0]
    r_seat = np.linalg.norm(pts - dom.seat, axis=1)
    near = lambda c, r: np.linalg.norm(pts - c, axis=1) <= r + 1e-9
    solid = near(dom.hip, dom.bore_radius + dom.bearing_land) | near(dom.knee, dom.bore_radius + dom.bearing_land)
    if not stadium_only and dom.seat_flange > 0:
        solid |= (r_seat <= dom.seat_radius + 1e-9) & (r_seat >= dom.seat_radius - dom.seat_flange)
    return Mesh(pts, bars, length, trib / length, ring(dom.hip), ring(dom.knee),
                np.where((r_seat <= dom.seat_radius + 1e-9) & (r_seat >= dom.seat_inner))[0], solid[bars].all(1),
                np.where(r_seat <= dom.seat_radius + 1e-9)[0])


def _equilibrium(m: Mesh, fixed: np.ndarray):
    """B (2 n_free x n_bars): node forces of unit bar tensions; free dofs exclude the fixed nodes."""
    n = len(m.nodes)
    e = (m.nodes[m.bars[:, 1]] - m.nodes[m.bars[:, 0]]) / m.length[:, None]
    rows, cols, vals = [], [], []
    for k, (a, b) in enumerate(m.bars):
        for node, sgn in ((a, 1.0), (b, -1.0)):
            rows += [2 * node, 2 * node + 1]
            cols += [k, k]
            vals += [sgn * e[k, 0], sgn * e[k, 1]]
    import scipy.sparse as sp
    B = sp.csr_matrix((vals, (rows, cols)), shape=(2 * n, len(m.bars)))
    free = np.setdiff1d(np.arange(2 * n), np.concatenate([2 * fixed, 2 * fixed + 1]))
    return B[free], free


def _torque_loads(m: Mesh, nodes: np.ndarray, centre: np.ndarray, torque: float) -> np.ndarray:
    """Pure couple on a node set: tangential forces ~ r, net force removed, scaled to the torque."""
    r = m.nodes[nodes] - centre
    f = np.column_stack([-r[:, 1], r[:, 0]])
    f -= f.mean(0)
    t = np.sum(r[:, 0] * f[:, 1] - r[:, 1] * f[:, 0])
    return f * torque / t


def load_cases(m: Mesh, dom: Domain, knee_flexions, motor_share: float) -> list[np.ndarray]:
    """Unit knee torque at each posture. Knee force from the shank = the quasi-static foot reaction
    (vertical, tau / (l2 sin(phi/2)) for equal links), its reaction at the hip ring (fixed). The
    torque reaction -tau on the thigh: motor_share of it at the seat (stator), the rest at the knee."""
    n = len(m.nodes)
    u = (dom.knee - dom.hip) / np.linalg.norm(dom.knee - dom.hip)
    l2 = np.linalg.norm(dom.knee - dom.hip)
    out = []
    for phi in knee_flexions:
        a = phi / 2  # angle hip->knee to hip->foot; the foot lies counter-clockwise of the thigh in all.STEP
        down = np.array([u[0] * math.cos(a) - u[1] * math.sin(a), u[0] * math.sin(a) + u[1] * math.cos(a)])
        f = np.zeros((n, 2))
        f[m.knee_ring] += -down / (l2 * math.sin(a)) / len(m.knee_ring)
        f[m.seat_nodes] += _torque_loads(m, m.seat_nodes, dom.seat, -motor_share)
        f[m.knee_ring] += _torque_loads(m, m.knee_ring, dom.knee, -(1 - motor_share))
        out.append(f.ravel())
    return out


@dataclass(frozen=True)
class Material:
    density: float
    young: float
    conductivity: float
    heat_capacity: float  # J/kg/K
    thickness: float  # plate


def _qol(x, y):
    """Elementwise x^2 / y as t with t y >= x^2 (rotated cones, y >= 0): returns t and its constraints."""
    t = cp.Variable(x.shape[0], nonneg=True)
    return t, [cp.SOC(t + y, cp.vstack([2 * x, t - y]), axis=0)]


class PlateProblem:
    """min mass s.t. compliance <= c_max per load case [and thermal resistance <= r_max]; x = w / w_max."""

    def __init__(self, m: Mesh, loads, mat: Material, c_max, thermal: dict | None = None, stress: float | None = None):
        self.m, self.mat = m, mat
        B, free = _equilibrium(m, m.hip_ring)
        nb = len(m.bars)
        self.x = cp.Variable(nb)
        cons = [self.x >= 0, self.x <= 1]
        if m.preserve.any():
            cons.append(self.x[np.where(m.preserve)[0]] == 1)
        flex = m.length / (mat.young * mat.thickness * m.w_max)
        for f, c in zip(loads, c_max):
            fs = np.linalg.norm(f)
            q = cp.Variable(nb)
            t, k = _qol(q, self.x)
            cons += k + [B @ q == f[free] / fs, (flex * fs**2 / c) @ t <= 1]  # scaled to O(1)
            if stress is not None:  # an equilibrium field within the allowable stress: no plastic collapse (lower-bound theorem)
                cons.append(cp.abs(q) * fs <= stress * mat.thickness * cp.multiply(m.w_max, self.x))
        self.r_max = None
        w = cp.multiply(m.w_max, self.x)
        if thermal is not None:
            self.r_max = cp.Parameter(nonneg=True)
            cons += self._thermal(w, thermal)
        self.mass = mat.density * mat.thickness * (m.length @ w)
        self.problem = cp.Problem(cp.Minimize(self.mass), cons)

    def _thermal(self, w, th: dict):
        m, mat = self.m, self.mat
        n, nb, ns = len(m.nodes), len(m.bars), len(m.seat_nodes)
        import scipy.sparse as sp
        flow, conv, cont = cp.Variable(nb), cp.Variable(n), cp.Variable(ns)  # bar a -> b, node -> air, housing -> seat node
        inc = sp.csr_matrix((np.r_[-np.ones(nb), np.ones(nb)], (np.r_[m.bars[:, 0], m.bars[:, 1]], np.r_[np.arange(nb), np.arange(nb)])), shape=(n, nb))
        inj = sp.csr_matrix((np.ones(ns), (m.seat_nodes, np.arange(ns))), shape=(n, ns))
        half = sp.csr_matrix((np.r_[m.length, m.length] / 2, (np.r_[m.bars[:, 0], m.bars[:, 1]], np.r_[np.arange(nb), np.arange(nb)])), shape=(n, nb))
        area = half @ w  # plate face area attributed to each node
        faces = np.full(n, 2.0)
        faces[m.covered] = 1.0  # the face under the R100 does not see air
        cond = mat.conductivity * mat.thickness / m.length
        parts = [_qol(flow, cp.multiply(cond, w)), _qol(conv, th["h_conv"] * cp.multiply(faces, area)),
                 _qol(cont, th["h_contact"] * (inj.T @ area))]
        cons = [inc @ flow + inj @ cont - conv == 0, cp.sum(cont) == 1.0]  # Q = 1 W, so dissipation = R_eff
        for t, k in parts:
            cons += k
        return cons + [sum(cp.sum(t) for t, _ in parts) <= self.r_max]

    def solve(self, r_max: float | None = None):
        if self.r_max is not None:
            self.r_max.value = r_max
        for opts in (SOLVER, dict(solver=cp.CLARABEL, max_iter=400), dict(solver=cp.SCS, eps=1e-7, max_iters=200000)):  # tight tolerances can stall near R_min
            try:
                self.problem.solve(**opts)
            except cp.SolverError:
                continue
            if self.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):  # callers re-check the design exactly
                return np.clip(self.x.value, 0, 1) * self.m.w_max
        return None


def plate_compliance(m: Mesh, loads, mat: Material, w: np.ndarray, stresses: list | None = None) -> list[float]:
    """Compliance of a given plate per load case (bars with w < 1e-9 w_max removed); elastic peak stresses appended to `stresses`."""
    B, free = _equilibrium(m, m.hip_ring)
    keep = w > 1e-9 * m.w_max
    out = []
    for f in loads:
        q = cp.Variable(int(keep.sum()))
        flex = m.length[keep] / (mat.young * mat.thickness * w[keep])
        prob = cp.Problem(cp.Minimize(flex @ cp.square(q)), [B[:, keep] @ q == f[free]])
        prob.solve(**SOLVER)
        out.append(float(prob.value))
        if stresses is not None:
            stresses.append(float(np.max(np.abs(q.value) / (mat.thickness * w[keep]))))
    return out


def thermal_resistance(m: Mesh, mat: Material, th: dict, w: np.ndarray) -> float:
    """R_eff housing -> air of a given plate: the minimum dissipation for Q = 1 W (Thomson)."""
    n, nb = len(m.nodes), len(m.bars)
    face = np.zeros(n)
    np.add.at(face, m.bars[:, 0], w * m.length / 2)
    np.add.at(face, m.bars[:, 1], w * m.length / 2)
    faces = np.full(n, 2.0)
    faces[m.covered] = 1.0
    # conductance matrix with the housing as node n, air grounded
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    g = mat.conductivity * mat.thickness * w / m.length
    a, b = m.bars[:, 0], m.bars[:, 1]
    gc = th["h_contact"] * face[m.seat_nodes]
    rows = np.r_[a, b, a, b, m.seat_nodes, np.full(len(m.seat_nodes), n), m.seat_nodes, np.full(len(m.seat_nodes), n), np.arange(n)]
    cols = np.r_[a, b, b, a, m.seat_nodes, np.full(len(m.seat_nodes), n), np.full(len(m.seat_nodes), n), m.seat_nodes, np.arange(n)]
    vals = np.r_[g, g, -g, -g, gc, gc, -gc, -gc, th["h_conv"] * faces * face + 1e-15]
    H = sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
    q = np.zeros(n + 1)
    q[n] = 1.0
    return float(spsolve(H.tocsc(), q)[n])


def properties(m: Mesh, mat: Material, w: np.ndarray) -> dict:
    """Mass, centre (x, z) and in-plane inertia about the centre of one plate (bars as slender strips)."""
    mass_i = mat.density * mat.thickness * w * m.length
    mid = 0.5 * (m.nodes[m.bars[:, 0]] + m.nodes[m.bars[:, 1]])
    mass = mass_i.sum()
    c = (mass_i[:, None] * mid).sum(0) / mass
    inertia = float(mass_i @ (np.sum((mid - c) ** 2, axis=1) + m.length**2 / 12))
    return dict(kg=float(mass), centre=c, inertia=inertia)
