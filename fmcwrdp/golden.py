"""Bit-accurate golden model of the complete range-Doppler / CFAR processing chain.

The model reproduces ``rtl/fmcw_rdp_top.v`` exactly (every rounding, saturation,
truncation and ordering convention), so RTL simulation results can be compared
*bit for bit* against it.  Processing steps per frame (``N_D`` chirps x ``N`` samples):

1.  ADC word -> internal word: ``x << frac_bits``
2.  range window (Q15 table)                                    [round-half-up]
3.  range FFT, full bit growth (R2SDF, bit-reversed output)
4.  keep bins ``0 .. N/2-1``; ``>> rng_shift`` (round) + saturate to ``mem_w`` bits  -> corner-turn memory
5.  optional static-clutter removal: subtract per-bin mean across chirps (round-half-up mean)
6.  Doppler window, Doppler FFT (full growth), fft-shift (flip MSB of the bin index)
7.  power ``re^2 + im^2``, ``>> pshift``, saturate to ``pw`` bits  -> range-Doppler power map
8.  1-D CA / GO / SO-CFAR along range for every Doppler bin
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cfar_theory, fxp
from .config import CFAR_CA, CFAR_GO, CFAR_SO, RadarConfig

I64 = np.int64


@dataclass
class FrameResult:
    ct_re: np.ndarray        # (N_D, N_RB)  corner-turn memory, [chirp][range bin]
    ct_im: np.ndarray
    dop_re: np.ndarray       # (N_D, N_RB)  Doppler-FFT output, [shifted Doppler bin][range bin]
    dop_im: np.ndarray
    rd_pwr: np.ndarray       # (N_D, N_RB)  saturated power map (uint, stored in int64)
    thr: np.ndarray          # (N_D, N_RB)  CFAR threshold (valid where ``avail``)
    avail: np.ndarray        # (N_RB,) bool: at least one reference half-window available
    det_mask: np.ndarray     # (N_D, N_RB)  bool
    detections: np.ndarray   # (n_det, 4) int64: [doppler bin, range bin, power, threshold]
    sat_range: int           # number of saturated range-FFT outputs (-> mem_w)
    sat_power: int           # number of saturated power words
    peak_range: int          # largest |component| inside the range FFT (overflow-proof check)
    peak_doppler: int


# ----------------------------------------------------------------------------- stages
def range_stage(cfg: RadarConfig, adc_i: np.ndarray, adc_q: np.ndarray):
    """Window + range FFT + requantisation.  ``adc_*``: ints of shape (N_D, N).  Returns (ct_re, ct_im, sat, peak)."""
    n, nd, nrb = cfg.n_samples, cfg.n_chirps, cfg.n_rbins
    xi = np.asarray(adc_i, dtype=I64) << cfg.frac_bits
    xq = np.asarray(adc_q, dtype=I64) << cfg.frac_bits
    assert xi.shape == (nd, n) and xq.shape == (nd, n)
    wq = fxp.window_table(cfg.win_range, n, cfg.win_frac)
    xi, xq = fxp.apply_window(xi, xq, wq, cfg.win_frac)
    yr, yi, peak = fxp.fft_sdf(xi, xq, cfg.n_log2, cfg.tw_w, return_peak=True)

    p_even = np.arange(0, n, 2)                                  # positions p with bin k < N/2
    k_of_p = fxp.bitrev(p_even >> 1, cfg.n_log2 - 1)
    sr = fxp.round_shift(yr[:, p_even], cfg.rng_shift)
    si = fxp.round_shift(yi[:, p_even], cfg.rng_shift)
    sat = fxp.sat_count(sr, cfg.mem_w) + fxp.sat_count(si, cfg.mem_w)
    sr = fxp.saturate(sr, cfg.mem_w)
    si = fxp.saturate(si, cfg.mem_w)
    ct_re = np.zeros((nd, nrb), dtype=I64)
    ct_im = np.zeros((nd, nrb), dtype=I64)
    ct_re[:, k_of_p] = sr
    ct_im[:, k_of_p] = si
    return ct_re, ct_im, sat, peak


def doppler_stage(cfg: RadarConfig, ct_re: np.ndarray, ct_im: np.ndarray):
    """Clutter removal + window + Doppler FFT + power.  Returns (dop_re, dop_im, power, sat_power, peak)."""
    nd, nrb = cfg.n_chirps, cfg.n_rbins
    xr = np.asarray(ct_re, dtype=I64).T.copy()      # (N_RB, N_D): one column per range bin
    xi = np.asarray(ct_im, dtype=I64).T.copy()
    if cfg.clutter_en:
        mr = (xr.sum(axis=1, keepdims=True) + (nd >> 1)) >> cfg.nd_log2
        mi = (xi.sum(axis=1, keepdims=True) + (nd >> 1)) >> cfg.nd_log2
        xr = fxp.saturate(xr - mr, cfg.mem_w)
        xi = fxp.saturate(xi - mi, cfg.mem_w)
    wq = fxp.window_table(cfg.win_doppler, nd, cfg.win_frac)
    xr, xi = fxp.apply_window(xr, xi, wq, cfg.win_frac)
    yr, yi, peak = fxp.fft_sdf(xr, xi, cfg.nd_log2, cfg.tw_w, return_peak=True)   # (N_RB, N_D) by position p

    d_of_p = fxp.bitrev(np.arange(nd), cfg.nd_log2) ^ (nd >> 1)   # fft-shifted Doppler index
    dop_re = np.zeros((nd, nrb), dtype=I64)
    dop_im = np.zeros((nd, nrb), dtype=I64)
    dop_re[d_of_p, :] = yr.T
    dop_im[d_of_p, :] = yi.T

    pwr = (dop_re * dop_re + dop_im * dop_im) >> cfg.pshift
    cap = (1 << cfg.pw) - 1
    sat_p = int(np.count_nonzero(pwr > cap))
    pwr = np.minimum(pwr, cap)
    return dop_re, dop_im, pwr, sat_p, peak


def cfar_stage(cfg: RadarConfig, pwr: np.ndarray, alpha_full: int | None = None, alpha_edge: int | None = None,
               mode: int | None = None, min_pwr: int | None = None):
    """1-D CFAR along the last axis (range).  Returns (thr, avail, det_mask)."""
    if alpha_full is None or alpha_edge is None:
        alpha_full, alpha_edge = cfar_theory.alphas_for(cfg)
    mode = cfg.cfar_mode if mode is None else mode
    min_pwr = cfg.min_pwr if min_pwr is None else min_pwr
    g, t, p = cfg.cfar_g, cfg.cfar_t, cfg.cfar_p
    pwr = np.asarray(pwr, dtype=I64)
    nd, m = pwr.shape
    cs = np.concatenate([np.zeros((nd, 1), dtype=I64), np.cumsum(pwr, axis=1)], axis=1)
    c = np.arange(m)
    lead_av = c >= p
    lag_av = (c + p) <= (m - 1)
    lead = np.zeros((nd, m), dtype=I64)
    lag = np.zeros((nd, m), dtype=I64)
    ci = c[lead_av]
    lead[:, ci] = cs[:, ci - g] - cs[:, ci - p]
    ci = c[lag_av]
    lag[:, ci] = cs[:, ci + p + 1] - cs[:, ci + g + 1]

    both = lead_av & lag_av
    if mode == CFAR_CA:
        both_ref = lead + lag
    elif mode == CFAR_GO:
        both_ref = np.maximum(lead, lag)
    elif mode == CFAR_SO:
        both_ref = np.minimum(lead, lag)
    else:
        raise ValueError("bad CFAR mode")
    ref = np.where(both, both_ref, np.where(lead_av, lead, np.where(lag_av, lag, 0)))
    alpha = np.where(both, alpha_full, alpha_edge).astype(I64)
    thr = (ref * alpha) >> cfg.alpha_f
    avail = lead_av | lag_av
    det = avail[None, :] & (pwr > thr) & (pwr >= min_pwr)
    return thr, avail, det


def list_detections(pwr: np.ndarray, thr: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Row-major (Doppler-major, then range) detection list ``[d, r, power, threshold]``."""
    d, r = np.nonzero(det)
    return np.stack([d, r, pwr[d, r], thr[d, r]], axis=1).astype(I64) if d.size else np.zeros((0, 4), dtype=I64)


# ----------------------------------------------------------------------------- frame
def process_frame(cfg: RadarConfig, adc_i: np.ndarray, adc_q: np.ndarray, alphas=None) -> FrameResult:
    ct_re, ct_im, sat_r, pk_r = range_stage(cfg, adc_i, adc_q)
    dop_re, dop_im, pwr, sat_p, pk_d = doppler_stage(cfg, ct_re, ct_im)
    a_full, a_edge = alphas if alphas is not None else cfar_theory.alphas_for(cfg)
    thr, avail, det = cfar_stage(cfg, pwr, a_full, a_edge)
    return FrameResult(ct_re, ct_im, dop_re, dop_im, pwr, thr, avail, det,
                       list_detections(pwr, thr, det), sat_r, sat_p, pk_r, pk_d)
