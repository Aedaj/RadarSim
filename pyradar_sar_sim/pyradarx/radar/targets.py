from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PointTarget:
    pos_m: np.ndarray  # (3,)
    rcs_m2: float = 1.0
    phase0_rad: float = 0.0  # optional static phase offset
    reflectivity: complex = 1+0j  # optional complex scaling

class TargetScene:
    def __init__(self, point_targets: list[PointTarget] | None = None):
        self.point_targets = list(point_targets) if point_targets else []

    def add(self, tgt: PointTarget):
        self.point_targets.append(tgt)
