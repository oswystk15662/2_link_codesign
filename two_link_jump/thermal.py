"""Jump count from a two-node (winding, housing) thermal network.

Each jump deposits its copper heat Q into the winding at once (the push lasts
~0.2-0.4 s, far shorter than the network's time constants), then the network
relaxes for one cycle period. The count is the number of jumps before the
winding exceeds its limit; it falls monotonically as Q rises, so minimising
copper heat per jump maximises the count.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class TwoNode:
    winding_j_per_k: float
    housing_j_per_k: float
    winding_housing_k_per_w: float
    housing_ambient_k_per_w: float


def jump_count(net: TwoNode, heat_per_jump_j: float, period_s: float, allowed_rise_k: float, limit: int = 10**7) -> float:
    """Jumps that keep the winding rise <= allowed_rise_k (math.inf if the periodic peak stays below it)."""
    cw, ch, rwh, rha = net.winding_j_per_k, net.housing_j_per_k, net.winding_housing_k_per_w, net.housing_ambient_k_per_w
    a = np.array([[-1 / (cw * rwh), 1 / (cw * rwh)], [1 / (ch * rwh), -(1 / rwh + 1 / rha) / ch]])
    relax = expm(a * period_s)
    kick = np.array([heat_per_jump_j / cw, 0.0])
    before = np.linalg.solve(np.eye(2) - relax, relax @ kick)  # periodic state just before a jump
    # Relative slack: at the threshold, rounding can keep the iterated peak just below the limit forever.
    if before[0] + kick[0] <= allowed_rise_k * (1 + 1e-9):
        return math.inf
    x = np.zeros(2)
    for n in range(limit):
        x = x + kick
        if x[0] > allowed_rise_k:
            return float(n)
        x = relax @ x
    raise RuntimeError("count exceeds limit")
