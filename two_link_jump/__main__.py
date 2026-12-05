"""uv run python -m two_link_jump CONFIG [--intervals K] [--out summary.json]"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tomllib
from pathlib import Path

from .model import Leg, coefficients
from .ocp import Drive, certify
from .thermal import TwoNode, jump_count

SOURCES = ("user", "catalog", "measured", "derived", "assumed")


def values(table: dict, where: str) -> dict:
    out = {}
    for key, item in table.items():
        if not (isinstance(item, dict) and isinstance(item.get("value"), (int, float)) and str(item.get("source", "")).startswith(SOURCES)):
            raise ValueError(f"{where}.{key} needs {{value = number, source = 'user|catalog|measured|derived|assumed:...'}}")
        out[key] = float(item["value"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--intervals", type=int, default=60)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    raw = args.config.read_bytes()
    cfg = tomllib.loads(raw.decode())
    leg, drive, task = Leg(**values(cfg["leg"], "leg")), Drive(**values(cfg["drive"], "drive")), values(cfg["task"], "task")
    c = coefficients(leg, args.intervals)
    certs = {"height": certify(c, drive, "height")}
    for objective in ("copper", "battery"):
        certs[objective] = certify(c, drive, objective, task["target_apex_com_m"])
    summary = {
        "config": str(args.config),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
        "intervals": args.intervals,
        "crouch_com_m": c.yc_start,
        "certificates": {k: {"bound": v.bound, "achieved": v.achieved, "relative_gap": v.gap,
                             "push": {n: x for n, x in v.push.items() if n != "b"}} for k, v in certs.items()},
        "battery_jumps": math.floor(task["usable_battery_j"] / certs["battery"].achieved),
        "battery_jumps_upper_bound": math.floor(task["usable_battery_j"] / certs["battery"].bound),
    }
    if "thermal" in cfg:
        net = TwoNode(**values(cfg["thermal"], "thermal"))
        count = lambda q: jump_count(net, q, task["cycle_period_s"], task["allowed_winding_rise_k"])
        summary["thermal_jumps"] = count(certs["copper"].achieved)
        summary["thermal_jumps_upper_bound"] = count(certs["copper"].bound)
    else:
        summary["thermal_jumps"] = "not computed: [thermal] table absent (two-node R100 model not yet measured)"
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
