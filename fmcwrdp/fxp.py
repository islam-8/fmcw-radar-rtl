"""Bit-exact fixed-point primitives shared by the golden model and the RTL test-benches.

Every function here mirrors an arithmetic operation implemented in ``rtl/*.v``.
Rounding convention everywhere: round-half-up,

    y = (x + 2**(s-1)) >> s        (arithmetic shift == floor division by 2**s)

which is exactly what ``(x + RND) >>> s`` synthesises to.  All arithmetic is carried
out in ``int64``; the width analysis in the README guarantees no intermediate
quantity exceeds 2**62 for the supported parameter ranges.
"""
from __future__ import annotations

import numpy as np

I64 = np.int64


# ----------------------------------------------------------------------------
# scalar helpers
# ----------------------------------------------------------------------------
def bitrev(x, nbits: int):
    """Bit-reverse the ``nbits`` LSBs of every element of ``x``."""
    x = np.asarray(x, dtype=I64)
    r = np.zeros_like(x)
    for i in range(nbits):
        r |= ((x >> i) & 1) << (nbits - 1 - i)
    return r


def round_shift(x, s: int):
    """Arithmetic right shift by ``s`` with round-half-up."""
    x = np.asarray(x, dtype=I64)
    if s <= 0:
        return x
    return (x + (1 << (s - 1))) >> s


def saturate(x, bits: int):
    """Clamp to the signed range of ``bits`` bits."""
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return np.clip(np.asarray(x, dtype=I64), lo, hi)


def sat_count(x, bits: int) -> int:
    """Number of elements of ``x`` outside the signed range of ``bits`` bits."""
    x = np.asarray(x, dtype=I64)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return int(np.count_nonzero((x < lo) | (x > hi)))


def to_unsigned(x, bits: int):
    """Two's-complement encode (for hex dumps)."""
    return np.asarray(x, dtype=I64) & ((1 << bits) - 1)


def to_signed(x, bits: int):
    """Two's-complement decode."""
    x = np.asarray(x, dtype=I64) & ((1 << bits) - 1)
    return np.where(x >= (1 << (bits - 1)), x - (1 << bits), x)


# ----------------------------------------------------------------------------
# ROM contents (twiddles, windows)
# ----------------------------------------------------------------------------
def twiddle_table(n_log2: int, tw_w: int):
    """Twiddle ROM for an ``N = 2**n_log2`` point FFT.

    Returns integer arrays ``(wr, wi)`` of length N/2 holding
    ``W_N^k = exp(-j*2*pi*k/N)`` in Q2.(tw_w-2) format (1.0 == 2**(tw_w-2)).
    """
    n = 1 << n_log2
    frac = tw_w - 2
    k = np.arange(n // 2)
    ang = 2.0 * np.pi * k / n
    scale = float(1 << frac)
    wr = np.floor(np.cos(ang) * scale + 0.5).astype(I64)
    wi = np.floor(-np.sin(ang) * scale + 0.5).astype(I64)
    return wr, wi


def window_float(name: str, n: int) -> np.ndarray:
    """Periodic (DFT-even) spectral window of length ``n``."""
    k = np.arange(n)
    ph = 2.0 * np.pi * k / n
    if name == "rect":
        return np.ones(n)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(ph)
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(ph)
    if name == "blackmanharris":
        return 0.35875 - 0.48829 * np.cos(ph) + 0.14128 * np.cos(2 * ph) - 0.01168 * np.cos(3 * ph)
    raise ValueError(f"unknown window '{name}'")


def window_table(name: str, n: int, win_frac: int = 15) -> np.ndarray:
    """Quantised window, unsigned, ``1.0 == 2**win_frac`` (so the table needs win_frac+1 bits)."""
    w = window_float(name, n)
    q = np.floor(w * (1 << win_frac) + 0.5).astype(I64)
    return np.clip(q, 0, 1 << win_frac)


def apply_window(xr, xi, wq, win_frac: int = 15):
    """Multiply complex data by an unsigned window table (broadcast over the last axis)."""
    wq = np.asarray(wq, dtype=I64)
    return round_shift(np.asarray(xr, dtype=I64) * wq, win_frac), round_shift(np.asarray(xi, dtype=I64) * wq, win_frac)


# ----------------------------------------------------------------------------
# R2SDF FFT (bit-exact model of rtl/fft_sdf.v)
# ----------------------------------------------------------------------------
def fft_out_width(w_in: int, n_log2: int) -> int:
    """Output component width of the full-growth FFT (no overflow possible)."""
    return w_in + n_log2 + 1


def fft_sdf(xr, xi, n_log2: int, tw_w: int = 16, return_peak: bool = False):
    """Bit-exact radix-2 DIF FFT with full bit growth.

    * No scaling: every butterfly stage grows the word by one bit.
    * Twiddles in Q2.(tw_w-2); each twiddle multiplication is rounded half-up to
      integer LSB (the LSB of the word at that stage).
    * Output is in **bit-reversed order**: element ``p`` of the result is ``X[bitrev(p)]``.
    * The last stage (twiddle == 1) has no multiplier.

    ``xr``/``xi`` have shape ``(..., N)``; the FFT runs along the last axis.
    """
    n = 1 << n_log2
    xr = np.asarray(xr, dtype=I64)
    xi = np.asarray(xi, dtype=I64)
    assert xr.shape == xi.shape and xr.shape[-1] == n, "last axis must have N samples"
    lead = xr.shape[:-1]
    wr_t, wi_t = twiddle_table(n_log2, tw_w)
    frac = tw_w - 2
    xr = xr.reshape(-1, n)
    xi = xi.reshape(-1, n)
    b = xr.shape[0]
    peak = 0
    for s in range(n_log2):
        d = n >> (s + 1)
        nb = 1 << s
        ar = xr.reshape(b, nb, 2, d)
        ai = xi.reshape(b, nb, 2, d)
        a_r, b_r = ar[:, :, 0, :], ar[:, :, 1, :]
        a_i, b_i = ai[:, :, 0, :], ai[:, :, 1, :]
        sum_r, sum_i = a_r + b_r, a_i + b_i
        dif_r, dif_i = a_r - b_r, a_i - b_i
        if d > 1:
            idx = np.arange(d, dtype=I64) << s
            w_r, w_i = wr_t[idx], wi_t[idx]
            t_r = round_shift(dif_r * w_r - dif_i * w_i, frac)
            t_i = round_shift(dif_r * w_i + dif_i * w_r, frac)
        else:
            t_r, t_i = dif_r, dif_i
        xr = np.stack([sum_r, t_r], axis=2).reshape(b, n)
        xi = np.stack([sum_i, t_i], axis=2).reshape(b, n)
        peak = max(peak, int(np.max(np.abs(xr))), int(np.max(np.abs(xi))))
    xr = xr.reshape(lead + (n,))
    xi = xi.reshape(lead + (n,))
    if return_peak:
        return xr, xi, peak
    return xr, xi


def fft_natural(xr, xi, n_log2: int, tw_w: int = 16):
    """Same as :func:`fft_sdf` but returned in natural frequency order (``X[k]``)."""
    n = 1 << n_log2
    yr, yi = fft_sdf(xr, xi, n_log2, tw_w)
    inv = np.argsort(bitrev(np.arange(n), n_log2))
    return yr[..., inv], yi[..., inv]
