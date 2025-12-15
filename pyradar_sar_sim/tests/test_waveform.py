import numpy as np
from pyradarx.radar.waveforms import lfm_chirp

def test_chirp_zero_outside_pulse():
    t = np.linspace(-1e-6, 20e-6, 1000)
    s = lfm_chirp(t, bandwidth_hz=10e6, pulse_length_s=10e-6)
    assert np.all(np.abs(s[(t<0) | (t>=10e-6)]) == 0.0)
