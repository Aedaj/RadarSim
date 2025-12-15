from __future__ import annotations
import numpy as np

def lfm_chirp(t: np.ndarray, bandwidth_hz: float, pulse_length_s: float, window: str|None=None) -> np.ndarray:
    """Complex baseband LFM chirp, defined on t in seconds.

    The chirp is non-zero only for 0 <= t < pulse_length_s.
    Instantaneous frequency sweeps over bandwidth_hz across the pulse.

    Returns complex64/128 array same shape as t.
    """
    t = np.asarray(t)
    k = bandwidth_hz / pulse_length_s  # chirp rate [Hz/s]
    phase = np.pi * k * (t**2)  # baseband LFM: exp(j*pi*k*t^2)
    s = np.exp(1j * phase)
    mask = (t >= 0) & (t < pulse_length_s)
    s = s * mask.astype(s.dtype)
    if window is not None:
        if window.lower() == "hann":
            w = np.zeros_like(t, dtype=float)
            idx = np.where(mask)[0]
            if idx.size:
                n = idx.size
                w[idx] = 0.5 - 0.5*np.cos(2*np.pi*np.arange(n)/max(n-1,1))
            s = s * w
        else:
            raise ValueError(f"Unknown window: {window}")
    return s

def matched_filter(tx: np.ndarray) -> np.ndarray:
    """Time-reversed conjugate of transmit waveform."""
    return np.conj(tx[::-1])
