"""Constants of a self-wound tubular (shaft-type) linear motor, ironless, for the ishiyama leg.

Rod: N40 magnets phi 8 x 30 mm, magnetised along the axis, stacked with like poles facing
(pole pitch 30 mm, period 60 mm) in a PTFE tube 8/10 mm. Coils: 3 (one per phase, wye),
pitch 20 mm (120 deg electrical), winding phi 0.6 mm wire on a bobbin bore 5.3 / wall 0.8 mm.

Each magnet is its equivalent lateral surface current Br/mu0 at radius 4 mm. A turn at
(r, z) links flux 2 pi r A_phi = sum over source loops of the mutual inductance; the phase
back-EMF per speed is d(lambda)/dx, which is also the force per ampere (air core).

DC equivalent for the optimiser (sinusoidal FOC, peak phase current I, SVPWM):
  F = 1.5 Kphi I, copper 1.5 R_ph I^2, line-line peak sqrt(3)(R_ph I + Kphi v) <= V_bus.
  With i = (sqrt(3)/2) I: Kt = Ke = sqrt(3) Kphi, R = 2 R_ph, V = Ke v + R i <= V_bus.

Usage: python scripts/tubular_motor.py [--write REPO_ROOT]   (writes configs/linear_tube/L01..L12.toml)
"""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * math.pi
BR = 1.26  # N40: 1.25-1.28 T
A_MAG, L_MAG = 4.0e-3, 30.0e-3
N_MAG = 7  # rod u = 0 .. 210 mm (CAD frame: pin B at u = -35 mm, coil centre = pin A at u = L - 35 mm)
R_IN = 6.1e-3  # winding inner radius: bore 5.3 mm (0.3 mm over the PTFE tube) + 0.8 mm wall, as all.STEP bobin_kai
WIDTH = 18.0e-3  # winding width per coil: 20 mm pitch - two 1 mm flanges
PITCH = 20.0e-3
WIRE_CU, WIRE_OD = 0.6e-3, 0.663e-3  # bare, max overall (JIS C 3202 2UEW 0.6)
PER_LAYER = int(WIDTH / WIRE_OD)  # 27
RHO_75 = 1.724e-8 * (1 + 0.00393 * 55)  # copper at 75 C (as the R100 resistance)
L_RANGE = (0.13232, 0.18151)  # pin distance over the push (crouch 1.5 rad -> take-off 0.7 rad)


def mutual(a, r, dz):
    """Mutual inductance of coaxial loops of radii a, r at axial distance dz."""
    k2 = 4 * a * r / ((a + r) ** 2 + dz**2)
    k = np.sqrt(k2)
    return MU0 * np.sqrt(a * r) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))


def flux(r, z, n_src=240):
    """Flux through a loop of radius r centred at axial position z (arrays broadcast), from the whole rod."""
    out = 0.0
    zs = (np.arange(n_src) + 0.5) / n_src * L_MAG
    for m in range(N_MAG):
        sign = 1 if m % 2 == 0 else -1
        src = m * L_MAG + zs
        out = out + sign * (BR / MU0) * (L_MAG / n_src) * mutual(A_MAG, r[..., None], z[..., None] - src).sum(-1)
    return out


def self_check():
    # On-axis Bz of the first magnet alone vs the closed form, via Bz = (1/r) d(r A)/dr = (1/(2 pi r)) dPhi/dr near r -> 0.
    global N_MAG
    keep, N_MAG = N_MAG, 1
    z, r = np.array([0.045]), 1e-4
    bz = (flux(np.array([r]), z) / (math.pi * r**2))[0]
    zc = z[0] - L_MAG / 2
    exact = BR / 2 * ((zc + L_MAG / 2) / math.hypot(zc + L_MAG / 2, A_MAG) - (zc - L_MAG / 2) / math.hypot(zc - L_MAG / 2, A_MAG))
    N_MAG = keep
    assert abs(bz / exact - 1) < 1e-3, (bz, exact)


def design(layers: int):
    turns = PER_LAYER * layers
    r_layer = R_IN + (np.arange(layers) + 0.5) * WIRE_OD
    z_turn = (np.arange(PER_LAYER) + 0.5) * WIRE_OD - PER_LAYER * WIRE_OD / 2  # about the coil centre
    du = 0.25e-3
    u = np.arange(0.05, 0.22, du)  # coil-centre positions along the rod (stroke + one period of margin)
    # lambda of one coil centred at u: sum over its turns
    lam = np.zeros_like(u)
    for r in r_layer:
        lam += flux(np.full((u.size, PER_LAYER), r), u[:, None] + z_turn[None, :]).sum(1)
    k = np.gradient(lam, du)  # V s/m per coil (= N/A)
    shift = int(round(PITCH / du))
    centre = lambda L: L - 0.035  # pin A in rod coordinates
    # phases a, b, c at coil centres A - 20, A, A + 20 mm; their EMF constants at assembly position x (pin A)
    idx = np.arange(shift, u.size - shift)
    ka, kb, kc = k[idx - shift], k[idx], k[idx + shift]
    x = u[idx]
    # Ideal sinusoidal commutation on the fundamental of the middle coil: force per peak amp
    period = 2 * L_MAG
    theta = 2 * math.pi * x / period
    sel = (x >= centre(L_RANGE[0])) & (x <= centre(L_RANGE[1]))
    c1 = 2 * np.mean(kb[sel] * np.cos(theta[sel])); s1 = 2 * np.mean(kb[sel] * np.sin(theta[sel]))
    kphi1, ph = math.hypot(c1, s1), math.atan2(s1, c1)
    ib = np.cos(theta - ph)
    # the a coil sits 20 mm before b: its EMF leads or lags by 120 deg; pick the sign that adds up
    f1 = ka * np.cos(theta - ph + 2 * math.pi / 3) + kb * ib + kc * np.cos(theta - ph - 2 * math.pi / 3)
    f2 = ka * np.cos(theta - ph - 2 * math.pi / 3) + kb * ib + kc * np.cos(theta - ph + 2 * math.pi / 3)
    f = f1 if abs(f1[sel].mean()) > abs(f2[sel].mean()) else f2
    f = np.abs(f[sel])  # force per peak phase amp over the push
    ll = np.max(np.abs(np.vstack([ka - kb, kb - kc, kc - ka]))[:, sel])  # line-line EMF per speed
    kt = f.mean() / (math.sqrt(3) / 2)
    r_mean = R_IN + layers * WIRE_OD / 2
    wire = turns * 2 * math.pi * r_mean
    r_ph = RHO_75 * wire / (math.pi * (WIRE_CU / 2) ** 2)
    cu = 3 * wire * math.pi * (WIRE_CU / 2) ** 2 * 8960
    return dict(layers=layers, turns=turns, r_out_mm=(R_IN + layers * WIRE_OD) * 1e3, kphi1=kphi1,
                kt=kt, ke=max(kt, ll), ripple=(f.max() - f.min()) / f.mean(), kt_min_over_push=f.min() / (math.sqrt(3) / 2),
                r_ph=r_ph, resistance=2 * r_ph, copper_kg=cu, motor_const=kt / math.sqrt(2 * r_ph))


# Rod side of the leg: all.STEP lower half minus its phi10 x 480 mm rod (37.70 cm3 x 7.5 = 0.2827 kg, centre 275 mm
# from pin B) gives the other parts 0.1020 kg at 123.8 mm, 6.0e-4 kg m2 about their centre; the new rod is 7 magnets
# (11.31 g each) + PTFE tube 210 mm (2.2 g/cm3, 13.1 g), centre 140 mm from pin B.
ROD_KG = N_MAG * math.pi * A_MAG**2 * L_MAG * 7500 + math.pi * (5e-3**2 - 4e-3**2) * N_MAG * L_MAG * 2200
OTHER_KG, OTHER_COM, OTHER_I = 0.3847 - 0.2827, 0.1238, 6.0e-4
ROD_COM = 0.035 + N_MAG * L_MAG / 2
LOWER_KG = OTHER_KG + ROD_KG
LOWER_COM = (OTHER_KG * OTHER_COM + ROD_KG * ROD_COM) / LOWER_KG
LOWER_I = OTHER_I + OTHER_KG * (LOWER_COM - OTHER_COM) ** 2 + ROD_KG * ((N_MAG * L_MAG) ** 2 / 12 + (ROD_COM - LOWER_COM) ** 2)
CAD_COIL_CU = 0.0280  # 3 coil_w in all.STEP upper_kg, replaced by the wound copper


def config(template: str, d: dict) -> str:
    tag = f"derived:scripts/tubular_motor.py {d['layers']} layers"
    sub = {
        "upper_kg": (0.1573 - CAD_COIL_CU + d["copper_kg"], f"{tag}: all.STEP upper 0.1573 kg with its 3 coil_w (28 g) replaced by the wound copper; bobbins as CAD"),
        "lower_kg": (LOWER_KG, f"{tag}: rod of {N_MAG} N40 phi8x30 in PTFE 8/10 x {N_MAG * 30} mm + the other all.STEP rod-side parts"),
        "lower_com_from_shank_pin_m": (LOWER_COM, f"{tag}: same parts along pin B -> A"),
        "lower_inertia_kg_m2": (LOWER_I, f"{tag}: same parts as slender rods about their common centre"),
    }
    out = []
    for line in template.splitlines():
        key = line.split("=")[0].strip()
        if key in sub:
            v, s = sub[key]
            line = f'{key} = {{value = {v:.6g}, source = "{s}"}}'
        if key == "copper_kg":
            line = f'copper_kg = {{value = {d["copper_kg"]:.6g}, source = "{tag}: 3 coils x {d["turns"]} turns x 2 pi r_mean x phi0.6 Cu"}}'
        out.append(line)
    text = "\n".join(out)
    text = text[: text.index("# Motor constants of the self-made coil")].rstrip() + "\n"
    head = (f"# Tubular motor wound by the user (2026-12-10): {d['turns']} turns per coil ({d['layers']} layers of {PER_LAYER}),"
            f" phi 0.6 mm, 3 coils at 20 mm pitch; rod {N_MAG} x N40 phi8x30 axial, like poles facing, in PTFE 8/10.\n"
            "# Constants from scripts/tubular_motor.py (field of the magnets' surface currents, ironless). Not measured.\n")
    drive = f"""
[drive]
efficiency = {{value = 1.0, source = "derived:direct drive"}}
kt = {{value = {d['kt']:.6g}, source = "{tag}: sqrt(3) x fundamental per-phase force constant, mean over the push (min {d['kt_min_over_push']:.4g}, ripple {d['ripple']:.3f}); Br 1.26 T assumed, bound [1.25, 1.28]"}}
ke = {{value = {d['ke']:.6g}, source = "{tag}: max(Kt, peak line-line back-EMF per speed over the push)"}}
resistance_ohm = {{value = {d['resistance']:.6g}, source = "{tag}: line-line = 2 x phase, copper at 75 C, leads not included"}}
current_limit_a = {{value = {50.0 * math.sqrt(3) / 2:.6g}, source = "assumed:driver 50 A peak phase current (driver not chosen; bound [20, 100]) x sqrt(3)/2 for the DC equivalent"}}
bus_voltage_v = {{value = 44.4, source = "user:2026-12-10 same 44.4 V system as the R100 (12S x 3.7 V, ideal bus)"}}
speed_limit = {{value = 14.1, source = "assumed:AMT102 15000 rpm on the z18 m1 pinion of the rack (all.STEP); no other limit known"}}
rotor_inertia = {{value = 0.0, source = "derived:moving rod is a leg body"}}
"""
    return head + text + drive


if __name__ == "__main__":
    self_check()
    rows = [design(n) for n in range(1, 13)]
    for d in rows:
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()))
    print(f"rod {ROD_KG:.4f} kg, lower {LOWER_KG:.4f} kg at {LOWER_COM:.4f} m, I {LOWER_I:.3e}")
    if len(sys.argv) == 3 and sys.argv[1] == "--write":
        from pathlib import Path
        root = Path(sys.argv[2])
        template = (root / "configs/ishiyama_linear.toml").read_text(encoding="utf-8")
        (root / "configs/linear_tube").mkdir(exist_ok=True)
        for d in rows:
            (root / f"configs/linear_tube/L{d['layers']:02d}.toml").write_text(config(template, d), encoding="utf-8")
