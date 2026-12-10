"""uv run --locked python -m two_link_jump CONFIG --jumps 1 10 100 [--ratios 8 12 16] [--intervals K] [--crouch-on-stop] [--out DIR]

For each gear ratio (rotary drive) and each required jump count, the highest
certified apex. Writes DIR/summary.json and DIR/rows.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import tomllib
from pathlib import Path

from tqdm import tqdm

from .cycle import Adiabatic, best_for_count
from .model import Actuator, Leg
from .ocp import Drive, Infeasible
from .thermal import TwoNode

SOURCES = ("user", "catalog", "measured", "derived", "assumed")


def values(table: dict, where: str) -> dict:
    out = {}
    for key, item in table.items():
        if not (isinstance(item, dict) and isinstance(item.get("value"), (int, float)) and str(item.get("source", "")).startswith(SOURCES)):
            raise ValueError(f"{where}.{key} needs {{value = number, source = 'user|catalog|measured|derived|assumed:...'}}")
        out[key] = float(item["value"])
    return out


def load(cfg: dict):
    actuator = Actuator(**values(cfg["actuator"], "actuator")) if "actuator" in cfg else None
    leg = Leg(**values(cfg["leg"], "leg"), actuator=actuator)
    if "drive" not in cfg:
        raise ValueError("[drive] absent: motor constants not yet supplied")
    drive = values(cfg["drive"], "drive")
    ratio = drive.pop("ratio", None)
    thermal = values(cfg["thermal"], "thermal")
    thermal = Adiabatic(**thermal) if set(thermal) == {"copper_kg"} else TwoNode(**thermal)
    return leg, Drive(**drive), ratio, thermal, values(cfg["task"], "task")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--jumps", type=int, nargs="+", required=True)
    ap.add_argument("--ratios", type=float, nargs="+", help="gear ratios to sweep (rotary drive only)")
    ap.add_argument("--intervals", type=int, default=60)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--crouch-on-stop", action="store_true", help="crouch held by a stop, motor off: no crouch heat or energy")
    args = ap.parse_args()
    raw = args.config.read_bytes()
    leg, drive, ratio, thermal, task = load(tomllib.loads(raw.decode()))
    ratios = args.ratios or [ratio]
    if args.ratios and leg.actuator is not None:
        raise SystemExit("--ratios applies to a rotary drive only")
    rows = []
    for n_ratio, jumps in tqdm(list(itertools.product(ratios, args.jumps)), desc="cases", unit="case"):
        row = {"ratio": n_ratio, "jumps": jumps}
        try:
            r = best_for_count(leg, drive, n_ratio, jumps, thermal, task["crouch_time_s"],
                               task["allowed_winding_rise_k"], task["usable_battery_j"], args.intervals, args.crouch_on_stop)
        except Infeasible as e:
            rows.append({**row, "status": f"infeasible: {e}"})
            continue
        except RuntimeError as e:  # numerical failure: reported, never counted as a design result
            rows.append({**row, "status": f"error: {e}"})
            continue
        p = r.certificate.push
        rows.append({**row, "status": "ok", "apex_bound_m": r.certificate.bound, "apex_m": r.certificate.achieved,
                     "relative_gap": r.certificate.gap, "rise_from_crouch_m": p["apex_rise_from_crouch_m"],
                     "push_copper_j": p["copper_j"], "crouch_copper_j": r.crouch["copper_j"],
                     "heat_budget_use": p["copper_j"] / r.heat_budget_j, "energy_budget_use": p["battery_j"] / r.energy_budget_j,
                     "voltage_use": p["voltage_use"], "current_use": p["current_use"], "speed_use": p["speed_use"],
                     "push_time_s": p["push_time_s"], "period_s": r.period_s})
    summary = {
        "config": str(args.config), "config_sha256": hashlib.sha256(raw).hexdigest(),
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
        "intervals": args.intervals, "crouch_on_stop": args.crouch_on_stop, "thermal_model": type(thermal).__name__, "rows": rows,
    }
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(text + "\n")
        with open(args.out / "rows.csv", "w", newline="") as f:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            csv.DictWriter(f, keys).writeheader()
            csv.DictWriter(f, keys).writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
