"""CFAR threshold design and closed-form / numerical detection theory (square-law detector).

Notation (all powers normalised to the *noise power per cell*, i.e. exponentially
distributed with unit mean under H0):

* ``n``    training cells per side (``cfar_t``);  full window = ``2 n`` cells
* the CFAR threshold is applied to the **sum** of the reference cells:  T = beta * sum(ref)
  (so  beta = alpha / N_ref  in the classic "alpha * mean" notation)
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, optimize, stats

from .config import CFAR_CA, CFAR_GO, CFAR_SO


# ----------------------------------------------------------------------------- Pfa
def pfa_ca(beta: float, n_ref: int) -> float:
    """CA-CFAR: Pfa = (1 + beta)^(-n_ref) for a threshold beta * sum of n_ref cells."""
    return (1.0 + beta) ** (-n_ref)


def _quad(f, **kw):
    return float(integrate.quad(f, 0.0, np.inf, epsabs=0.0, epsrel=1e-10, limit=500, **kw)[0])


def pfa_so(beta: float, n_side: int) -> float:
    """SO-CFAR (threshold = beta * min(sum_lead, sum_lag)), n_side cells per side.

    E[exp(-beta*min(L,R))] with L,R ~ Gamma(n):  pdf of the minimum is 2 f(m) (1 - F(m)).
    """
    n = n_side
    return _quad(lambda m: np.exp(-beta * m) * 2.0 * stats.gamma.pdf(m, n) * stats.gamma.sf(m, n))


def pfa_go(beta: float, n_side: int) -> float:
    """GO-CFAR (threshold = beta * max(sum_lead, sum_lag)); pdf of the maximum is 2 f(m) F(m).

    (Integrated directly: the identity E[e^-b*max] = 2(1+b)^-n - E[e^-b*min] cancels catastrophically.)
    """
    n = n_side
    return _quad(lambda m: np.exp(-beta * m) * 2.0 * stats.gamma.pdf(m, n) * stats.gamma.cdf(m, n))


def solve_beta(mode: int, pfa: float, n_side: int) -> float:
    """Threshold multiplier (applied to the selected reference *sum*) that yields ``pfa`` in noise."""
    if mode == CFAR_CA:
        return pfa ** (-1.0 / (2 * n_side)) - 1.0
    fn = pfa_go if mode == CFAR_GO else pfa_so
    g = lambda lb: np.log(fn(np.exp(lb), n_side)) - np.log(pfa)
    lb = optimize.brentq(g, np.log(1e-6), np.log(1e4), xtol=1e-12, rtol=1e-12, maxiter=200)
    return float(np.exp(lb))


def beta_edge(pfa: float, n_side: int) -> float:
    """Single-sided window (n_side cells) used at the range-profile edges."""
    return pfa ** (-1.0 / n_side) - 1.0


def quantise_alpha(beta: float, frac_bits: int, word_bits: int) -> int:
    q = int(np.floor(beta * (1 << frac_bits) + 0.5))
    if not 0 <= q < (1 << word_bits):
        raise ValueError(f"threshold factor {beta:.4g} does not fit {word_bits}-bit Q.{frac_bits}")
    return q


def design_alphas(mode: int, pfa: float, n_side: int, frac_bits: int = 16, word_bits: int = 24):
    """Return ``(alpha_full, alpha_edge)`` as unsigned fixed-point integers (``frac_bits`` fractional)."""
    full = solve_beta(mode, pfa, n_side)
    edge = beta_edge(pfa, n_side)
    return quantise_alpha(full, frac_bits, word_bits), quantise_alpha(edge, frac_bits, word_bits)


def alphas_for(cfg):
    """Quantised (alpha_full, alpha_edge) for a :class:`RadarConfig`."""
    return design_alphas(cfg.cfar_mode, cfg.pfa, cfg.cfar_t, cfg.alpha_f, cfg.alpha_w)


def effective_pfa(alpha_q: int, frac_bits: int, mode: int, n_side: int) -> float:
    """Pfa actually realised by a quantised full-window threshold factor (ideal i.i.d. exponential cells)."""
    beta = alpha_q / float(1 << frac_bits)
    if mode == CFAR_CA:
        return pfa_ca(beta, 2 * n_side)
    return pfa_go(beta, n_side) if mode == CFAR_GO else pfa_so(beta, n_side)


# ----------------------------------------------------------------------------- Pd
def pd_ca_swerling0(snr_db, beta: float, n_ref: int):
    """Pd of CA-CFAR for a non-fluctuating target (Swerling 0 / Marcum), per-cell SNR in dB.

    X = |A e^{j phi} + n|^2 is non-central chi-square; the reference sum is Gamma(n_ref).
    """
    snr_db = np.atleast_1d(np.asarray(snr_db, dtype=float))
    out = np.empty_like(snr_db)
    for i, s in enumerate(snr_db):
        snr = 10.0 ** (s / 10.0)

        def f(z):
            return stats.gamma.pdf(z, n_ref) * stats.ncx2.sf(2.0 * beta * z, 2, 2.0 * snr)

        out[i] = integrate.quad(f, 0.0, np.inf, epsabs=0.0, epsrel=1e-9, limit=500)[0]
    return out


def pd_ca_swerling1(snr_db, beta: float, n_ref: int):
    """Pd of CA-CFAR for a Rayleigh-fluctuating (Swerling I/II) target: closed form."""
    snr = 10.0 ** (np.atleast_1d(np.asarray(snr_db, dtype=float)) / 10.0)
    return (1.0 + beta / (1.0 + snr)) ** (-n_ref)


def required_snr_db(pd_target: float, beta: float, n_ref: int, lo=-5.0, hi=40.0) -> float:
    """SNR [dB] needed for ``pd_target`` (Swerling 0, CA-CFAR)."""
    g = lambda s: float(pd_ca_swerling0(s, beta, n_ref)[0]) - pd_target
    return float(optimize.brentq(g, lo, hi, xtol=1e-4))


# ----------------------------------------------------------------------------- window-aware (correlated) design
def window_corr_eigs(window_name: str, n_samples: int, win_frac: int, t: int) -> np.ndarray:
    """Eigenvalues (unit mean) of the T x T covariance of ``t`` adjacent range-bin noise samples.

    White noise filtered by the range window w[n] gives DFT bins with
    ``E[X_k X_{k+l}^*] ~ sum_n w[n]^2 exp(+j 2 pi l n / N)``.  For Hann: r_1 = -2/3, r_2 = +1/6, r_{l>=3} = 0.
    A sum of ``t`` such cells is a weighted sum of exponentials, ``S = sum_j lambda_j E_j``.
    """
    from .fxp import window_table

    w = window_table(window_name, n_samples, win_frac).astype(float)
    n = np.arange(n_samples)
    w2 = w ** 2
    r = np.array([(w2 * np.exp(-2j * np.pi * l * n / n_samples)).sum() / w2.sum() for l in range(t)])
    c = np.array([[r[i - j] if i >= j else np.conj(r[j - i]) for j in range(t)] for i in range(t)])
    return np.linalg.eigvalsh(c)


def pfa_ca_corr(beta: float, lam: np.ndarray, sides: int = 2) -> float:
    """Exact CA-CFAR Pfa for window-correlated reference cells: prod_j (1 + beta*lambda_j)^(-sides)."""
    return float(np.prod((1.0 + beta * np.asarray(lam)) ** (-sides)))


def beta_ca_corr(pfa: float, lam: np.ndarray, sides: int = 2) -> float:
    g = lambda b: np.log(pfa_ca_corr(b, lam, sides)) - np.log(pfa)
    return float(optimize.brentq(g, 1e-6, 1e4, xtol=1e-12, rtol=1e-12, maxiter=300))


def alphas_ca_window_aware(cfg):
    """Quantised (alpha_full, alpha_edge) for CA-CFAR that account for the range window's bin correlation."""
    lam = window_corr_eigs(cfg.win_range, cfg.n_samples, cfg.win_frac, cfg.cfar_t)
    return (quantise_alpha(beta_ca_corr(cfg.pfa, lam, 2), cfg.alpha_f, cfg.alpha_w),
            quantise_alpha(beta_ca_corr(cfg.pfa, lam, 1), cfg.alpha_f, cfg.alpha_w))


def pd_ca_corr_mc(snr_db, beta: float, lam: np.ndarray, sides: int = 2, n: int = 400_000, seed: int = 7):
    """Pd of CA-CFAR (non-fluctuating target) with window-correlated reference cells, ideal arithmetic.

    The reference sum is S = sum_j lambda_j E_j (E_j ~ Exp(1), eigenvalues replicated for each side) and the
    cell under test is |sqrt(snr) + n|^2, n ~ CN(0, 1).  Monte-Carlo with ``n`` draws per SNR point.
    """
    rng = np.random.default_rng(seed)
    snr_db = np.atleast_1d(np.asarray(snr_db, dtype=float))
    lam_all = np.tile(np.asarray(lam, dtype=float), sides)
    out = np.empty_like(snr_db)
    for i, sdb in enumerate(snr_db):
        a = np.sqrt(10.0 ** (sdb / 10.0))
        s_ref = rng.exponential(1.0, (n, lam_all.size)) @ lam_all
        x = np.abs(a + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)) ** 2
        out[i] = float(np.mean(x > beta * s_ref))
    return out
