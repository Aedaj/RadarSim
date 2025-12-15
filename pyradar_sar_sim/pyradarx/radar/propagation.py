from __future__ import annotations
import numpy as np
from .constants import c0, k_B, db2lin

def radar_equation_power_pr(Pt_w, Gt_lin, Gr_lin, wavelength_m, rcs_m2, R_m, L_lin=1.0):
    """Monostatic radar equation (power) for a point target."""
    return (Pt_w * Gt_lin * Gr_lin * (wavelength_m**2) * rcs_m2) / (((4*np.pi)**3) * (R_m**4) * L_lin)

def complex_awgn(shape, sigma2):
    """Complex circular AWGN with per-sample variance sigma2 (E[|n|^2]=sigma2)."""
    sigma = np.sqrt(sigma2/2.0)
    return sigma*(np.random.randn(*shape) + 1j*np.random.randn(*shape))

def thermal_noise_variance(noise_figure_lin, noise_temp_k, fs_hz):
    """Approx. noise power in a sampled complex baseband stream.

    Using Pn = kTB * NF, with B ~ fs_hz.
    """
    return k_B * noise_temp_k * fs_hz * noise_figure_lin
