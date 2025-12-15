from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .constants import c0, db2lin

@dataclass(frozen=True)
class RadarConfig:
    # waveform
    fc_hz: float = 10e9          # carrier [Hz]
    bandwidth_hz: float = 200e6  # chirp bandwidth [Hz]
    pulse_length_s: float = 10e-6 # pulse duration [s]
    prf_hz: float = 1500.0       # pulse repetition frequency [Hz]
    fs_hz: float = 400e6         # fast-time sampling rate [Hz]

    # power / rx
    tx_power_w: float = 100.0     # transmit power [W]
    tx_gain_dbi: float = 30.0     # transmit antenna gain [dBi]
    rx_gain_dbi: float = 30.0     # receive antenna gain [dBi]
    system_loss_db: float = 3.0   # lumped losses [dB]
    noise_figure_db: float = 4.0  # receiver noise figure [dB]
    noise_temp_k: float = 290.0   # reference temperature [K]

    # simulation controls
    n_pulses: int = 512
    max_range_m: float = 5000.0  # max unambiguous range window used for fast-time buffer

    @property
    def wavelength_m(self) -> float:
        return c0 / self.fc_hz

    @property
    def pri_s(self) -> float:
        return 1.0 / self.prf_hz

    @property
    def n_fast(self) -> int:
        # enough samples to cover up to max_range and the pulse length
        t_window = 2*self.max_range_m/c0 + self.pulse_length_s
        return int(np.ceil(t_window * self.fs_hz))

    @property
    def fast_time_s(self) -> np.ndarray:
        return np.arange(self.n_fast) / self.fs_hz

    @property
    def tx_gain_lin(self) -> float:
        return db2lin(self.tx_gain_dbi)

    @property
    def rx_gain_lin(self) -> float:
        return db2lin(self.rx_gain_dbi)

    @property
    def system_loss_lin(self) -> float:
        return db2lin(self.system_loss_db)

    @property
    def noise_figure_lin(self) -> float:
        return db2lin(self.noise_figure_db)
