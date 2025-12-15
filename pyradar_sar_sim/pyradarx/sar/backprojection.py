from __future__ import annotations
import numpy as np
from ..radar.constants import c0

def _interp1_linear_complex(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Vectorized linear interpolation for complex y at fractional indices x."""
    n = y.shape[0]
    x0 = np.floor(x).astype(np.int64)
    frac = x - x0
    valid = (x0 >= 0) & (x0 < n-1)
    out = np.zeros_like(x, dtype=np.complex128)
    x0v = x0[valid]
    out[valid] = y[x0v]*(1-frac[valid]) + y[x0v+1]*frac[valid]
    return out

def backproject_2d(range_compressed: np.ndarray,
                   platform_positions_m: np.ndarray,
                   x_grid_m: np.ndarray,
                   y_grid_m: np.ndarray,
                   z0_m: float,
                   fs_hz: float,
                   fc_hz: float) -> np.ndarray:
    """2D backprojection image on z=z0 plane.

    This is the brute-force, 'works for basically anything' image former.
    It's also computationally expensive: O(Npulses * Npixels).

    range_compressed: (n_pulses, n_fast_rc) complex
    platform_positions_m: (n_pulses, 3)
    """
    rc = np.asarray(range_compressed, dtype=np.complex128)
    pos = np.asarray(platform_positions_m, dtype=float)
    x = np.asarray(x_grid_m, dtype=float)
    y = np.asarray(y_grid_m, dtype=float)

    ny = y.size
    nx = x.size
    X, Y = np.meshgrid(x, y)  # (ny, nx)

    img = np.zeros((ny, nx), dtype=np.complex128)
    two_pi = 2*np.pi

    for p in range(pos.shape[0]):
        dx = X - pos[p,0]
        dy = Y - pos[p,1]
        dz = z0_m - pos[p,2]
        R = np.sqrt(dx*dx + dy*dy + dz*dz)
        tau = 2.0*R/c0
        idx = tau*fs_hz
        s = _interp1_linear_complex(rc[p], idx.ravel()).reshape(ny, nx)
        ph = two_pi * (2.0*fc_hz*R/c0)
        img += s * (np.cos(ph) + 1j*np.sin(ph))
    return img

def backproject_3d(range_compressed: np.ndarray,
                   platform_positions_m: np.ndarray,
                   x_grid_m: np.ndarray,
                   y_grid_m: np.ndarray,
                   z_grid_m: np.ndarray,
                   fs_hz: float,
                   fc_hz: float) -> np.ndarray:
    """3D backprojection by stacking 2D planes (computationally heavy)."""
    z = np.asarray(z_grid_m, dtype=float)
    vol = np.zeros((len(z), len(y_grid_m), len(x_grid_m)), dtype=np.complex128)
    for iz, z0 in enumerate(z):
        vol[iz] = backproject_2d(range_compressed, platform_positions_m,
                                 x_grid_m, y_grid_m, z0, fs_hz, fc_hz)
    return vol
