from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class Platform:
    """Simple kinematic platform model for SAR.

    Provides positions at each pulse index.
    Coordinates are in meters in an arbitrary Cartesian frame.

    For a stripmap/broadside example:
        - x along-track (azimuth)
        - y cross-track
        - z up
    """
    p0_m: np.ndarray   # shape (3,)
    v_mps: np.ndarray  # shape (3,)

    def position(self, t_s: float) -> np.ndarray:
        return self.p0_m + self.v_mps * t_s

    def positions_for_pulses(self, n_pulses: int, pri_s: float) -> np.ndarray:
        t = np.arange(n_pulses) * pri_s
        return self.p0_m[None,:] + t[:,None] * self.v_mps[None,:]
