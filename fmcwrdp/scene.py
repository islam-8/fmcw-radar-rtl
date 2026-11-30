"""Synthetic FMCW beat-signal generation (targets, clutter, noise, DC offset, ADC quantisation).

Signal model (complex baseband after I/Q de-chirp mixing), chirp ``m``, fast-time sample ``n``::

    tau_m  = 2 (R0 + v m T_pri) / c                       round-trip delay at the start of chirp m
    f_d    = 2 v f_c / c                                  Doppler shift (mid-sweep carrier f_c)
    f_0    = f_c - B/2                                    ramp start frequency
    s[m,n] = A exp{ j [ 2 pi f_0 tau_m  - pi S tau_m^2  +  2 pi (S tau_m + f_d) n / f_s  + phi0 ] }

Positive ``v`` = receding target (range increasing).  Per-sample input SNR is defined as
``A^2 / (2 sigma^2)`` with ``sigma`` the per-component (I or Q) noise standard deviation in LSB.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import C0, RadarConfig


@dataclass(frozen=True)
class Target:
    range_m: float
    velocity_mps: float
    snr_db: float                  # per-sample complex SNR at the ADC input
    phase: Optional[float] = None  # initial phase [rad]; random when None
    label: str = ""


def reference_range(cfg: RadarConfig, t: Target) -> float:
    """Range the processor actually reports: the target range at the centre of the coherent interval.

    The range estimate is derived from the beat frequency integrated over the whole frame, i.e. it refers to the
    window centre (chirp N_D/2 of a symmetric window), not to the first chirp:  R0 + v * (N_D/2) * T_pri.
    """
    return t.range_m + t.velocity_mps * (cfg.n_chirps / 2.0) * cfg.t_pri


def amplitude(snr_db: float, sigma_lsb: float) -> float:
    return sigma_lsb * np.sqrt(2.0 * 10.0 ** (snr_db / 10.0))


def beat_signal(cfg: RadarConfig, targets: Sequence[Target], sigma_lsb: float, rng: np.random.Generator) -> np.ndarray:
    """Noise-free complex beat signal of all targets, shape (N_D, N)."""
    m = np.arange(cfg.n_chirps, dtype=float)[:, None]
    n = np.arange(cfg.n_samples, dtype=float)[None, :]
    s = np.zeros((cfg.n_chirps, cfg.n_samples), dtype=complex)
    f0 = cfg.fc - 0.5 * cfg.bandwidth                            # ramp start frequency (fc is the centre)
    for t in targets:
        a = amplitude(t.snr_db, sigma_lsb)
        phi0 = rng.uniform(0.0, 2.0 * np.pi) if t.phase is None else t.phase
        tau = 2.0 * (t.range_m + t.velocity_mps * m * cfg.t_pri) / C0
        fd = 2.0 * t.velocity_mps * cfg.fc / C0                 # Doppler at mid-sweep (carrier = fc)
        ph = 2.0 * np.pi * f0 * tau - np.pi * cfg.slope * tau ** 2 \
            + 2.0 * np.pi * (cfg.slope * tau + fd) * n / cfg.fs + phi0
        s += a * np.exp(1j * ph)
    return s


def digitise(cfg: RadarConfig, x: np.ndarray):
    """Round + clip to the ADC range; returns (I, Q) int64 arrays."""
    lo, hi = -(1 << (cfg.adc_bits - 1)), (1 << (cfg.adc_bits - 1)) - 1
    return (np.clip(np.round(x.real), lo, hi).astype(np.int64),
            np.clip(np.round(x.imag), lo, hi).astype(np.int64))


def synth_frame(cfg: RadarConfig, targets: Sequence[Target] = (), sigma_lsb: float = 4.0,
                rng: Optional[np.random.Generator] = None, dc: Sequence[float] = (0.0, 0.0)):
    """One frame of ADC samples (I, Q), each shape (N_D, N), including thermal noise and a DC offset."""
    rng = np.random.default_rng() if rng is None else rng
    shape = (cfg.n_chirps, cfg.n_samples)
    x = beat_signal(cfg, targets, sigma_lsb, rng) if len(targets) else np.zeros(shape, dtype=complex)
    x = x + sigma_lsb * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    x = x + (dc[0] + 1j * dc[1])
    return digitise(cfg, x)


def tone_frame(cfg: RadarConfig, cells: Sequence[tuple], sigma_lsb: float = 4.0,
               rng: Optional[np.random.Generator] = None):
    """Bin-centred synthetic frame: ``cells`` = [(range_bin, shifted_doppler_bin, snr_db), ...].

    Tones sit exactly on FFT bin centres (no scalloping), which makes post-processing SNR exactly
    ``snr_in + processing_gain`` -- used for Pd / Pfa validation against closed-form theory.
    """
    rng = np.random.default_rng() if rng is None else rng
    m = np.arange(cfg.n_chirps)[:, None]
    n = np.arange(cfg.n_samples)[None, :]
    shape = (cfg.n_chirps, cfg.n_samples)
    x = sigma_lsb * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    for (r, d, snr) in cells:
        k_dop = int(d) ^ (cfg.n_chirps >> 1)           # natural FFT Doppler bin
        a = amplitude(snr, sigma_lsb)
        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        x = x + a * np.exp(1j * (2.0 * np.pi * (r * n / cfg.n_samples + k_dop * m / cfg.n_chirps) + phi0))
    return digitise(cfg, x)


# ---------------------------------------------------------------------------------------------
# Reference demonstration scene: four small UAV-like movers, a closely spaced pair, static clutter
# ---------------------------------------------------------------------------------------------
def demo_targets() -> list:
    return [
        Target(62.30, +7.40, -18.0, label="UAV-A"),
        Target(121.10, -11.60, -17.0, label="UAV-B"),
        Target(151.50, +18.20, -13.0, label="UAV-C"),
        Target(88.00, +3.00, -16.0, label="pair-1"),
        Target(90.20, +3.00, -16.0, label="pair-2"),
    ]


def demo_clutter() -> list:
    """Static (zero-Doppler) reflectors: ground clutter, a pole and a TX-RX leakage line."""
    return [
        Target(1.50, 0.0, +20.0, label="leakage"),
        Target(20.20, 0.0, +12.0, label="clutter-1"),
        Target(47.70, 0.0, +8.0, label="clutter-2"),
        Target(133.40, 0.0, +10.0, label="clutter-3"),
    ]
