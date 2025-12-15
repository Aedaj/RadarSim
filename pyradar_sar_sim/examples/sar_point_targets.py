import numpy as np
import matplotlib.pyplot as plt

from pyradarx.radar.config import RadarConfig
from pyradarx.radar.waveforms import lfm_chirp
from pyradarx.radar.platform import Platform
from pyradarx.radar.targets import PointTarget, TargetScene
from pyradarx.radar.constants import c0
from pyradarx.radar.propagation import radar_equation_power_pr, complex_awgn, thermal_noise_variance
from pyradarx.sar.processing import range_compress
from pyradarx.sar.backprojection import backproject_2d

def simulate_raw(cfg: RadarConfig, platform: Platform, scene: TargetScene):
    # time bases
    t_fast = cfg.fast_time_s
    tx = lfm_chirp(t_fast, cfg.bandwidth_hz, cfg.pulse_length_s, window="hann")
    # pulse times and positions
    pos = platform.positions_for_pulses(cfg.n_pulses, cfg.pri_s)

    raw = np.zeros((cfg.n_pulses, cfg.n_fast), dtype=np.complex128)

    for p in range(cfg.n_pulses):
        plat = pos[p]
        for tgt in scene.point_targets:
            R = np.linalg.norm(tgt.pos_m - plat)
            tau = 2*R/c0
            # delayed chirp
            t_shift = t_fast - tau
            s_del = lfm_chirp(t_shift, cfg.bandwidth_hz, cfg.pulse_length_s, window="hann")
            # propagation phase at carrier (baseband mixing)
            phase = np.exp(-1j*2*np.pi*cfg.fc_hz*tau + 1j*tgt.phase0_rad)
            # amplitude from radar equation (field amplitude ~ sqrt(P_r))
            Pr = radar_equation_power_pr(cfg.tx_power_w, cfg.tx_gain_lin, cfg.rx_gain_lin,
                                         cfg.wavelength_m, tgt.rcs_m2, R, cfg.system_loss_lin)
            amp = np.sqrt(Pr) * tgt.reflectivity
            raw[p] += amp * s_del * phase

    # add AWGN
    sigma2 = thermal_noise_variance(cfg.noise_figure_lin, cfg.noise_temp_k, cfg.fs_hz)
    raw += complex_awgn(raw.shape, sigma2)
    return raw, tx, pos

def main():
    cfg = RadarConfig(
        fc_hz=9.6e9, bandwidth_hz=200e6, pulse_length_s=10e-6,
        prf_hz=1500, fs_hz=400e6, n_pulses=384, max_range_m=6000,
        tx_power_w=50.0, tx_gain_dbi=30.0, rx_gain_dbi=30.0
    )

    # Platform: 150 m/s at 3 km altitude, flying along +x, looking at ground near y=0
    platform = Platform(p0_m=np.array([-400.0, -2000.0, 3000.0]),
                        v_mps=np.array([150.0, 0.0, 0.0]))

    # Two point targets on ground
    scene = TargetScene([
        PointTarget(pos_m=np.array([0.0, 0.0, 0.0]), rcs_m2=10.0),
        PointTarget(pos_m=np.array([30.0, 40.0, 0.0]), rcs_m2=3.0),
    ])

    raw, tx, pos = simulate_raw(cfg, platform, scene)
    rc = range_compress(raw, tx, axis=-1)

    # Image grid (ground plane)
    x = np.linspace(-100, 100, 256)
    y = np.linspace(-100, 100, 256)
    img = backproject_2d(rc, pos, x, y, z0_m=0.0, fs_hz=cfg.fs_hz, fc_hz=cfg.fc_hz)

    plt.figure()
    plt.imshow(20*np.log10(np.abs(img) + 1e-12), extent=[x.min(), x.max(), y.max(), y.min()])
    plt.xlabel("x [m] (along-track)")
    plt.ylabel("y [m] (cross-track)")
    plt.title("SAR backprojection (dB magnitude)")
    plt.colorbar(label="dB")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
