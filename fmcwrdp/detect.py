"""Host-side detection post-processing: peak extraction, sub-bin interpolation, physical units.

The RTL emits one record per CFAR-exceeding *cell*; a single target typically lights up a small
cluster of adjacent cells (window main-lobe).  This module reduces clusters to targets:

1. keep a detected cell only if it is a local maximum of the power map in its 3x3 neighbourhood
2. refine the peak per axis: closed-form amplitude-ratio interpolation that is *exact* for a Hann window
   (Grandke), otherwise a quadratic fit to the log-power of the three bins around the peak
3. convert to range / velocity, compensating the FMCW range-Doppler coupling  R = R_meas - v f_c / S
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import RadarConfig


@dataclass
class TargetEstimate:
    d_bin: float          # fractional (fft-shifted) Doppler bin
    r_bin: float          # fractional range bin
    range_m: float
    velocity_mps: float
    power: int
    snr_db: float         # peak power over the local CFAR threshold-implied noise level


def _parabolic(a: float, b: float, c: float) -> float:
    """Vertex offset of the parabola through (-1,a), (0,b), (+1,c); values are log-powers."""
    den = a - 2.0 * b + c
    if den == 0.0:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _hann_interp(a_m: float, a_0: float, a_p: float) -> float:
    """Exact fractional-bin offset of a tone under a (periodic) Hann window from three *amplitudes*.

    |W(d)| ~ sin(pi d) / (pi d (1 - d^2)), hence for the larger neighbour  alpha = (1 + |d|) / (2 - |d|)
    and  d = sign * (2 alpha - 1) / (alpha + 1).   Noise-free the estimate is exact.
    """
    if a_0 <= 0.0:
        return 0.0
    if a_p >= a_m:
        alpha, sign = a_p / a_0, 1.0
    else:
        alpha, sign = a_m / a_0, -1.0
    return float(np.clip(sign * (2.0 * alpha - 1.0) / (alpha + 1.0), -0.5, 0.5))


def to_physical(cfg: RadarConfig, d_bin: float, r_bin: float):
    """(fractional Doppler bin, fractional range bin) -> (range [m], velocity [m/s])."""
    v = (d_bin - cfg.n_chirps / 2.0) * cfg.vel_res
    r_meas = r_bin * cfg.range_res
    return r_meas - v * cfg.fc / cfg.slope, v


def extract_targets(cfg: RadarConfig, pwr: np.ndarray, det_mask: np.ndarray, thr: np.ndarray | None = None) -> List[TargetEstimate]:
    nd, m = pwr.shape
    pf = np.asarray(pwr, dtype=float)
    out: List[TargetEstimate] = []
    for d, r in zip(*np.nonzero(det_mask)):
        lo_d, hi_d = max(d - 1, 0), min(d + 2, nd)
        lo_r, hi_r = max(r - 1, 0), min(r + 2, m)
        if pf[d, r] < pf[lo_d:hi_d, lo_r:hi_r].max():
            continue                                   # not a local maximum
        # tie-break: plateau of equal values -> keep the first (raster order)
        patch = pf[lo_d:hi_d, lo_r:hi_r]
        if (patch == pf[d, r]).sum() > 1:
            ys, xs = np.nonzero(patch == pf[d, r])
            if (lo_d + ys[0], lo_r + xs[0]) != (d, r):
                continue
        dd = rr = 0.0
        lp = np.log10(np.maximum(pf, 1.0))
        amp = np.sqrt(pf)
        if 0 < r < m - 1:
            if cfg.win_range == "hann":
                rr = _hann_interp(amp[d, r - 1], amp[d, r], amp[d, r + 1])
            else:
                rr = _parabolic(lp[d, r - 1], lp[d, r], lp[d, r + 1])
        if 0 < d < nd - 1:
            if cfg.win_doppler == "hann":
                dd = _hann_interp(amp[d - 1, r], amp[d, r], amp[d + 1, r])
            else:
                dd = _parabolic(lp[d - 1, r], lp[d, r], lp[d + 1, r])
        rng_m, vel = to_physical(cfg, d + dd, r + rr)
        snr = float('nan')
        if thr is not None and thr[d, r] > 0:
            # threshold = beta * sum(ref) ; ratio of peak to threshold in dB (detection margin)
            snr = 10.0 * np.log10(pf[d, r] / float(thr[d, r]))
        out.append(TargetEstimate(d + dd, r + rr, float(rng_m), float(vel), int(pwr[d, r]), float(snr)))
    return out


def match_targets(truth, estimates: List[TargetEstimate], max_range_err=3.0, max_vel_err=4.0):
    """Greedy nearest-neighbour association; returns list of (truth_index, estimate_index or None)."""
    used = set()
    pairs = []
    for i, t in enumerate(truth):
        best, best_cost = None, None
        for j, e in enumerate(estimates):
            if j in used:
                continue
            dr, dv = abs(e.range_m - t.range_m), abs(e.velocity_mps - t.velocity_mps)
            if dr > max_range_err or dv > max_vel_err:
                continue
            cost = (dr / max_range_err) ** 2 + (dv / max_vel_err) ** 2
            if best_cost is None or cost < best_cost:
                best, best_cost = j, cost
        if best is not None:
            used.add(best)
        pairs.append((i, best))
    return pairs
