"""TIS and HFS field waveforms (V/m)."""
import numpy as np

import config


def time_axis_ms(duration_ms, fs_hz):
    n = int(duration_ms * fs_hz * 1e-3)
    return np.arange(n) * (1000.0 / fs_hz)


def tis(t_ms, carrier_amp, f1=config.F1_HZ, f2=config.F2_HZ):
    """Two co-linear carriers of amplitude A; peak of the summed field is 2A."""
    t_s = t_ms * 1e-3
    return carrier_amp * (np.sin(2 * np.pi * f1 * t_s) + np.sin(2 * np.pi * f2 * t_s))


def tis_carriers(t_ms, carrier_amp, f1=config.F1_HZ, f2=config.F2_HZ):
    t_s = t_ms * 1e-3
    return carrier_amp * np.sin(2 * np.pi * f1 * t_s), carrier_amp * np.sin(2 * np.pi * f2 * t_s)


def hfs(t_ms, carrier_amp, f=config.F1_HZ, factor=config.HFS_AMPLITUDE_FACTOR):
    return factor * carrier_amp * np.sin(2 * np.pi * f * t_ms * 1e-3)


def carrier_from_tis_peak(peak):
    return peak / 2.0


def stimulus_onset_ms(pad_start_ms=config.PAD_START_MS):
    return pad_start_ms + 2.0
