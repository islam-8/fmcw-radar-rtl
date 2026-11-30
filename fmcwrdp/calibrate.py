"""Empirical (Monte-Carlo) CFAR threshold calibration on the bit-accurate noise-only chain.

Why: the closed-form CFAR designs assume independent reference cells.  A tapered range window
makes adjacent range bins correlated (Hann: r1 = -2/3, r2 = 1/6), which inflates the variance of
the reference sum and therefore the false-alarm rate (x2.2 at Pfa 1e-3, x5.8 at 1e-5 for CA-CFAR).
For CA-CFAR an exact closed form exists (:func:`cfar_theory.alphas_ca_window_aware`; it agrees with the
Monte-Carlo value to ~1 % in beta and serves as a cross-check).  For every mode the threshold is
found here from the empirical quantile of the CFAR test statistic

    rho = p_CUT / ref_sum        (Pfa(beta) = P[rho > beta])

measured on noise-only frames passed through the *actual fixed-point chain*, which also captures
quantisation effects.  The quantile is taken at ~1000 exceedances (+/- 3 %): 1e8 cells (~7000 frames) for Pfa = 1e-5.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import cfar_theory, golden, scene
from .config import CFAR_CA, CFAR_GO, CFAR_SO, RadarConfig

CACHE_FILE = Path(__file__).resolve().parent.parent / "results" / "cfar_calibration.json"
DEFAULT_SEED = 20260101


def noise_power_maps(cfg: RadarConfig, n_frames: int, seed: int = 1, sigma_lsb: float = 4.0):
    """Yield ``(N_D, N_RB)`` int64 power maps of noise-only frames processed by the golden chain."""
    rng = np.random.default_rng(seed)
    for _ in range(n_frames):
        ai, aq = scene.synth_frame(cfg, [], sigma_lsb, rng)
        ct_re, ct_im, _, _ = golden.range_stage(cfg, ai, aq)
        _, _, pwr, _, _ = golden.doppler_stage(cfg, ct_re, ct_im)
        yield pwr


def usable_rows(cfg: RadarConfig) -> np.ndarray:
    """Doppler rows whose noise statistics are unaffected by static-clutter removal (excludes DC +/- 1)."""
    rows = np.ones(cfg.n_chirps, dtype=bool)
    if cfg.clutter_en:
        dc = cfg.n_chirps // 2
        rows[dc - 1:dc + 2] = False
    return rows


def interior_statistics(cfg: RadarConfig, pwr: np.ndarray, mode: int):
    """CFAR test statistics for all interior cells (both half-windows available).

    Returns ``(rho_full, rho_single)``: ``p / ref`` for the configured full window, and the pooled
    single-sided statistics ``p / lead_sum`` and ``p / lag_sum`` (used at the profile edges).
    """
    g, t, p = cfg.cfar_g, cfg.cfar_t, cfg.cfar_p
    m = pwr.shape[1]
    cs = np.concatenate([np.zeros((pwr.shape[0], 1), dtype=np.int64), np.cumsum(pwr, axis=1)], axis=1)
    c = np.arange(p, m - p)
    lead = cs[:, c - g] - cs[:, c - p]
    lag = cs[:, c + p + 1] - cs[:, c + g + 1]
    ref = {CFAR_CA: lead + lag, CFAR_GO: np.maximum(lead, lag), CFAR_SO: np.minimum(lead, lag)}[mode]
    cut = pwr[:, c]
    return cut / np.maximum(ref, 1), np.concatenate([(cut / np.maximum(lead, 1)).ravel(), (cut / np.maximum(lag, 1)).ravel()])


def default_frames(cfg: RadarConfig, target_exceedances: int = 1000) -> int:
    """Noise-only frames needed for ~``target_exceedances`` false alarms (+/- 3 % quantile-count error)."""
    cells = int(usable_rows(cfg).sum()) * (cfg.n_rbins - 2 * cfg.cfar_p)
    return int(np.clip(np.ceil(target_exceedances / (cfg.pfa * cells)), 100, 8000))


def _top_k(buf: np.ndarray, new: np.ndarray, k: int) -> np.ndarray:
    """Streaming merge keeping only the ``k`` largest values seen so far (constant memory)."""
    cat = np.concatenate([buf, new]) if buf.size else new
    if cat.size > k:
        cat = np.partition(cat, cat.size - k)[cat.size - k:]
    return cat


@lru_cache(maxsize=64)
def calibrate_betas(cfg: RadarConfig, n_frames: int = 0, seed: int = DEFAULT_SEED):
    """Monte-Carlo thresholds ``(beta_full, beta_edge)`` meeting ``cfg.pfa`` on the noise-only fixed-point chain.

    Only the ``k = Pfa x (number of cells)`` largest test statistics are retained (streaming top-k), so memory
    stays constant for the ~1e8 cells needed at Pfa = 1e-5.
    """
    n_frames = n_frames or default_frames(cfg)
    rows = usable_rows(cfg)
    cells_full = n_frames * int(rows.sum()) * (cfg.n_rbins - 2 * cfg.cfar_p)
    k_full = max(int(round(cfg.pfa * cells_full)), 1)
    k_single = max(int(round(cfg.pfa * 2 * cells_full)), 1)
    top_full = np.empty(0)
    top_single = np.empty(0)
    for pwr in noise_power_maps(cfg, n_frames, seed):
        rf, rs = interior_statistics(cfg, pwr[rows], cfg.cfar_mode)
        top_full = _top_k(top_full, rf.ravel(), k_full)
        top_single = _top_k(top_single, rs, k_single)
    return float(top_full.min()), float(top_single.min())


def _cache_key(cfg: RadarConfig, n_frames: int, seed: int) -> str:
    return (f"{cfg.win_range}/{cfg.win_doppler}|N{cfg.n_log2}|ND{cfg.nd_log2}|clutter{int(cfg.clutter_en)}|"
            f"G{cfg.cfar_g}|T{cfg.cfar_t}|mode{cfg.cfar_mode}|pfa{cfg.pfa:.3e}|AF{cfg.alpha_f}|AW{cfg.alpha_w}|"
            f"frac{cfg.frac_bits}|tw{cfg.tw_w}|mem{cfg.mem_w}|rs{cfg.rng_shift}|frames{n_frames}|seed{seed}")


def calibrated_alphas(cfg: RadarConfig, n_frames: int = 0, seed: int = DEFAULT_SEED, use_cache: bool = True):
    """Window-aware quantised ``(alpha_full, alpha_edge)`` (Monte-Carlo, all CFAR modes).

    Results are deterministic (fixed seed) and cached in ``results/cfar_calibration.json`` so that
    only the first call for a configuration costs the ~20 s Monte-Carlo run.
    """
    n_frames = n_frames or default_frames(cfg)
    key = _cache_key(cfg, n_frames, seed)
    cache = {}
    if use_cache and CACHE_FILE.exists():
        try:
            cache = json.loads(CACHE_FILE.read_text())
        except json.JSONDecodeError:
            cache = {}
        if key in cache:
            return tuple(cache[key])
    bf, be = calibrate_betas(cfg, n_frames, seed)
    out = (cfar_theory.quantise_alpha(bf, cfg.alpha_f, cfg.alpha_w),
           cfar_theory.quantise_alpha(be, cfg.alpha_f, cfg.alpha_w))
    if use_cache:
        cache[key] = list(out)
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=1, sort_keys=True) + "\n")
    return out


def measure_pfa(cfg: RadarConfig, alphas, n_frames: int, seed: int):
    """Noise-only false-alarm statistics of the golden chain: returns dict with interior/edge counts."""
    rows = usable_rows(cfg)
    p = cfg.cfar_p
    m = cfg.n_rbins
    fa_in = cells_in = fa_edge = cells_edge = 0
    for pwr in noise_power_maps(cfg, n_frames, seed):
        thr, avail, det = golden.cfar_stage(cfg, pwr, alphas[0], alphas[1])
        d = det[rows]
        fa_in += int(d[:, p:m - p].sum())
        cells_in += d.shape[0] * (m - 2 * p)
        fa_edge += int(d[:, :p].sum() + d[:, m - p:].sum())
        cells_edge += d.shape[0] * 2 * p
    return dict(fa_interior=fa_in, cells_interior=cells_in, pfa_interior=fa_in / cells_in,
                fa_edge=fa_edge, cells_edge=cells_edge, pfa_edge=fa_edge / max(cells_edge, 1))
