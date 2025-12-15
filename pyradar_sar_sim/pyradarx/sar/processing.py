from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve
from ..radar.waveforms import matched_filter

def range_compress(raw: np.ndarray, tx: np.ndarray, axis: int = -1) -> np.ndarray:
    """Matched-filter (range compression) along fast-time axis.

    raw: complex array (..., n_fast)
    tx: transmit waveform (n_tx)
    Returns: complex array (..., n_fast + n_tx - 1)
    """
    h = matched_filter(tx)
    # Use FFT convolution for speed; apply along last axis by reshaping.
    raw = np.asarray(raw)
    orig_shape = raw.shape
    n_fast = orig_shape[axis]
    # move axis to last
    x = np.moveaxis(raw, axis, -1)
    x2 = x.reshape(-1, n_fast)
    y2 = np.empty((x2.shape[0], n_fast + h.size - 1), dtype=np.complex128)
    for i in range(x2.shape[0]):
        y2[i] = fftconvolve(x2[i], h, mode='full')
    y = y2.reshape(*x.shape[:-1], y2.shape[-1])
    y = np.moveaxis(y, -1, axis)
    return y
