"""Heat-sinking thigh link designs (two_link_jump/link.py) and the jumps they allow.

uv run --locked python scripts/thigh_link_study.py --ratios 4 5 --jumps 1 100 1000 10000 --intervals 60 --out results/<dir>

For each material and mesh size: the lightest pair of plates for a series of thermal-resistance targets
(plate 1 carries the R100 and its heat, plate 2 only loads; each takes half the load), then the leg with
the R100 on the thigh and the two-node network with the plate in parallel to the motor's own path to air
(R_ha_eff = R_ha || R_link, plate 1's heat capacity lumped into the housing node), and the certified apex
for each gear ratio and jump count. Baseline rows: the R100 on the hip slider with the thigh as a uniform
bar (the configs so far) and the R100 on the thigh with the CAD PLA plates as they are.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from two_link_jump.__main__ import load, values  # noqa: E402
from two_link_jump.cycle import best_for_count  # noqa: E402
from two_link_jump.link import Domain, Material, PlateProblem, load_cases, mesh, plate_compliance, properties, thermal_resistance  # noqa: E402
from two_link_jump.model import G  # noqa: E402
from two_link_jump.ocp import Infeasible  # noqa: E402
from two_link_jump.thermal import TwoNode  # noqa: E402

TARGETS = (1.05, 1.25, 1.6, 2.5, 4.0)  # x R_min of the full plate


def designs(link: dict, h: float, materials: list[str]):
    d = link["domain"]
    dom = Domain(np.array([d["hip_x"], d["hip_z"]]), np.array([d["knee_x"], d["knee_z"]]), d["plate_radius"], d["bore_radius"],
                 np.array([d["seat_x"], d["seat_z"]]), d["seat_radius"], d["seat_inner"], d["bearing_land"], d["seat_flange"])
    ld = link["loads"]
    torque = ld["design_ratio"] * DRIVE.kt * DRIVE.current_limit_a * DRIVE.efficiency / 2  # per plate
    m, ms = mesh(dom, h), mesh(dom, h, stadium_only=True)
    flex = (ld["crouch_knee_rad"], ld["takeoff_knee_rad"])
    cases = [f * torque for f in load_cases(m, dom, flex, ld["motor_share"])]
    pla = Material(**{k: link["pla"][k] for k in ("density", "young", "conductivity", "heat_capacity", "thickness")})
    c_ref = plate_compliance(ms, [f * torque for f in load_cases(ms, dom, flex, ld["motor_share"])], pla, ms.w_max)
    th = {k: link["thermal"][k] for k in ("h_conv", "h_contact")}
    out = []
    cad = properties(ms, pla, ms.w_max)  # the CAD plates as they are (solid stadium)
    out.append(dict(material="pla", h=h, name="cad_plates", plate1=cad, plate2=cad, r_link=math.inf, w1=ms.w_max, mesh=ms, dom=dom))
    for name in materials:
        p = link[name]
        mat = Material(**{k: p[k] for k in ("density", "young", "conductivity", "heat_capacity", "thickness")})
        w2 = PlateProblem(m, cases, mat, c_ref, stress=p["allowable_stress"]).solve()
        if w2 is None:
            raise RuntimeError(f"{name}: no plate meets the CAD stiffness and the stress limit")
        r_min = thermal_resistance(m, mat, th, m.w_max)
        prob = PlateProblem(m, cases, mat, c_ref, th, stress=p["allowable_stress"])
        r_free = thermal_resistance(m, mat, th, w2)
        for t in [None, *TARGETS]:
            r = r_free if t is None else t * r_min
            if t is not None and r >= r_free:
                continue
            w1 = w2 if t is None else prob.solve(r)
            if w1 is None:
                continue
            peak = []
            out.append(dict(material=name, h=h, name=f"{name}_R{r:.2f}" if t else f"{name}_stiffness_only", plate1=properties(m, mat, w1),
                            plate2=properties(m, mat, w2), r_link=thermal_resistance(m, mat, th, w1), r_target=r, w1=w1, mesh=m, dom=dom,
                            heat_capacity=properties(m, mat, w1)["kg"] * mat.heat_capacity,
                            compliance=plate_compliance(m, cases, mat, w1, peak), c_ref=c_ref, r_min=r_min,
                            elastic_stress_over_allowable=max(peak) / p["allowable_stress"]))
    for o in out:
        if o["name"] == "cad_plates":
            o["heat_capacity"] = cad["kg"] * pla.heat_capacity
    return out


def thigh_leg(base, link: dict, design: dict, ratio: float):
    """Thigh = two plates + bearings etc. (half at each joint) + the R100 at the seat, in the thigh's own terms."""
    pr, dom = link["parts"], design["dom"]
    hip, knee, seat = dom.hip, dom.knee, dom.seat
    bodies = [(design["plate1"]["kg"], design["plate1"]["centre"], design["plate1"]["inertia"]),
              (design["plate2"]["kg"], design["plate2"]["centre"], design["plate2"]["inertia"]),
              (pr["other_thigh_kg"] / 2, hip, 0.0), (pr["other_thigh_kg"] / 2, knee, 0.0), (pr["motor_kg"], seat, pr["motor_inertia"])]
    mass = sum(b[0] for b in bodies)
    c = sum(b[0] * np.asarray(b[1]) for b in bodies) / mass
    inertia = sum(b[2] + b[0] * float(np.sum((np.asarray(b[1]) - c) ** 2)) for b in bodies)
    length = np.linalg.norm(knee - hip)
    u = (knee - hip) / length
    n = np.array([-u[1], u[0]])  # foot side: counter-clockwise of hip -> knee in all.STEP
    return dataclasses.replace(base, body_kg=pr["hip_parts_kg"], thigh_kg=mass, thigh_com_from_hip=float((c - hip) @ u / length),
                               thigh_com_lateral_m=float((c - hip) @ n), thigh_inertia_kg_m2=float(inertia),
                               thigh_rotor_coupling_kg_m2=pr["rotor_spin_sign"] * DRIVE.rotor_inertia * ratio)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("configs/ishiyama_r100_twonode_est.toml"))
    ap.add_argument("--link", type=Path, default=Path("configs/thigh_link.toml"))
    ap.add_argument("--ratios", type=float, nargs="+", default=[4.0, 5.0])
    ap.add_argument("--jumps", type=int, nargs="+", default=[1, 100, 1000, 10000])
    ap.add_argument("--intervals", type=int, default=60)
    ap.add_argument("--materials", nargs="+", default=["aluminium", "pla"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    global DRIVE
    leg, DRIVE, _, net, task = load(tomllib.loads(args.base.read_text(encoding="utf-8")))
    link = {k: values(v, k) for k, v in tomllib.loads(args.link.read_text(encoding="utf-8")).items()}
    all_designs = []
    for h in (link["mesh"]["h_coarse"], link["mesh"]["h_fine"]):
        all_designs += designs(link, h, args.materials)
    args.out.mkdir(parents=True, exist_ok=True)
    table = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in
              dict(material=d["material"], h_mm=d["h"] * 1e3, name=d["name"], r_link_k_per_w=d["r_link"], plate1_kg=d["plate1"]["kg"],
                   plate2_kg=d["plate2"]["kg"], heat_capacity_j_per_k=d["heat_capacity"],
                   compliance_over_cad=max(np.array(d["compliance"]) / np.array(d["c_ref"])) if "compliance" in d else 1.0,
                   r_target_k_per_w=d.get("r_target", math.nan), r_min_full_plate=d.get("r_min", math.nan),
                   elastic_stress_over_allowable=d.get("elastic_stress_over_allowable", math.nan)).items()} for d in all_designs]
    with open(args.out / "designs.csv", "w", newline="") as f:
        csv.DictWriter(f, list(table[0])).writeheader()
        csv.DictWriter(f, list(table[0])).writerows(table)
    fine = [d for d in all_designs if d["h"] == link["mesh"]["h_fine"]]
    (args.out / "plates.json").write_text(json.dumps([dict(name=d["name"], nodes=d["mesh"].nodes.tolist(), bars=d["mesh"].bars.tolist(),
                                                           w=np.asarray(d["w1"]).tolist(), thickness=None) for d in fine]))
    rows = []
    cases = [("slider_bar", None)] + [(d["name"], d) for d in fine]
    for (name, d), ratio, jumps in tqdm([(c, r, n) for c in cases for r in args.ratios for n in args.jumps], desc="cases", unit="case"):
        if d is None:  # the configs so far: R100 on the slider, thigh a uniform bar, no link heat path
            lg, th = leg, net
        else:
            lg = thigh_leg(leg, link, d, ratio)
            r_eff = 1 / (1 / net.housing_ambient_k_per_w + (0 if math.isinf(d["r_link"]) else 1 / d["r_link"]))
            th = TwoNode(net.winding_j_per_k, net.housing_j_per_k + (0 if math.isinf(d["r_link"]) else d["heat_capacity"]),
                         net.winding_housing_k_per_w, r_eff)
        row = dict(design=name, ratio=ratio, jumps=jumps)
        try:
            r = best_for_count(lg, DRIVE, ratio, jumps, th, task["crouch_time_s"], task["allowed_winding_rise_k"],
                               task["usable_battery_j"], args.intervals)
        except Infeasible as e:
            rows.append({**row, "status": f"infeasible: {e}"})
            continue
        except RuntimeError as e:
            rows.append({**row, "status": f"error: {e}"})
            continue
        p = r.certificate.push
        rows.append({**row, "status": "ok", "thigh_kg": lg.thigh_kg, "rise_from_crouch_m": p["apex_rise_from_crouch_m"],
                     "flight_rise_m": p["takeoff_com_speed_m_s"] ** 2 / (2 * G), "relative_gap": r.certificate.gap,
                     "heat_budget_use": p["copper_j"] / r.heat_budget_j, "current_use": p["current_use"], "voltage_use": p["voltage_use"],
                     "period_s": r.period_s})
    with open(args.out / "rows.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        csv.DictWriter(f, keys).writeheader()
        csv.DictWriter(f, keys).writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(dict(
        base=str(args.base), link=str(args.link), intervals=args.intervals,
        git=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
        designs=table, rows=rows), indent=2) + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
