#!/usr/bin/env python3
"""Fixed-point arithmetic budget of the range-FFT datapath.

For a grid of (extra fractional bits, twiddle word length) the bit-exact FFT model is compared with an
exact (double-precision) FFT of the same windowed data:

  * noise-like input  (ADC thermal noise sigma = 4 LSB): arithmetic-error-to-signal ratio  -> SNR loss
  * full-scale tone   (2047 LSB I/Q amplitude, bin-centred): SQNR of the FFT output

and the corner-turn word-length trade-off (rng_shift): processing-gain loss vs saturation headroom.

Outputs: results/fft_precision.json, docs/figures/fft_precision.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmcwrdp import fxp, golden, scene  # noqa: E402
from fmcwrdp.config import DEFAULT  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
L = 9
N = 1 << L
FRAC_LIST = (0, 1, 2, 3)
TW_LIST = (8, 10, 12, 14, 16, 18)
SIGMA = 4.0


def fft_error(xr, xi, frac, tw_w, win="hann"):
    """Return (signal_power, error_power) of the fixed-point FFT vs exact FFT of identical windowed data."""
    wq = fxp.window_table(win, N, 15)
    zr, zi = xr << frac, xi << frac
    xw_r, xw_i = fxp.apply_window(zr, zi, wq, 15)                       # includes window-multiply rounding
    yr, yi = fxp.fft_sdf(xw_r, xw_i, L, tw_w)
    ref_in = (zr + 1j * zi) * (wq / 32768.0)
    perm = fxp.bitrev(np.arange(N), L)
    ref = np.fft.fft(ref_in, axis=-1)[..., perm]
    err = (yr + 1j * yi) - ref
    return float(np.mean(np.abs(ref) ** 2)), float(np.mean(np.abs(err) ** 2)), ref


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    nblk = 64
    noise_i = np.clip(np.round(SIGMA * rng.standard_normal((nblk, N))), -2048, 2047).astype(np.int64)
    noise_q = np.clip(np.round(SIGMA * rng.standard_normal((nblk, N))), -2048, 2047).astype(np.int64)
    n = np.arange(N)
    k0 = 37
    tone_i = np.round(2047 * np.cos(2 * np.pi * k0 * n / N)).astype(np.int64)[None, :].repeat(8, 0)
    tone_q = np.round(2047 * np.sin(2 * np.pi * k0 * n / N)).astype(np.int64)[None, :].repeat(8, 0)

    grid = []
    for frac in FRAC_LIST:
        for tw in TW_LIST:
            ps, pe, _ = fft_error(noise_i, noise_q, frac, tw)
            ts, te, ref = fft_error(tone_i, tone_q, frac, tw)
            # tone SQNR: tone bin power vs total error power (all bins)
            peak = float(np.max(np.abs(ref)) ** 2)
            tone_sqnr = 10 * np.log10(peak / (te * N))
            noise_sqnr = 10 * np.log10(ps / pe)
            loss = 10 * np.log10(1 + pe / ps)
            grid.append(dict(frac_bits=frac, tw_w=tw, noise_sqnr_db=float(noise_sqnr), snr_loss_db=float(loss),
                             tone_sqnr_db=float(tone_sqnr)))
            print(f"frac={frac} tw={tw:2d}: noise-input SQNR {noise_sqnr:6.1f} dB (SNR loss {loss:.4f} dB) | full-scale tone SQNR {tone_sqnr:6.1f} dB")

    # --- corner-turn word length trade-off (rng_shift) on the complete chain -----------------------------------
    cfg0 = DEFAULT
    pg = cfg0.processing_gain_db()
    snr_in, r_bin, d_row = -12.0, 100, 20
    shift_rows = []
    for sh in (4, 5, 6, 7, 8):
        cfg = cfg0.with_(rng_shift=sh)
        peak, noise = [], []
        for f in range(30):
            r = np.random.default_rng(8800 + f)
            ai, aq = scene.tone_frame(cfg, [(r_bin, d_row, snr_in)], SIGMA, r)
            res = golden.process_frame(cfg, ai, aq)
            p = res.rd_pwr.astype(float)
            peak.append(p[d_row, r_bin])
            mask = np.ones_like(p, bool)
            mask[d_row - 3:d_row + 4, r_bin - 3:r_bin + 4] = False
            mask[cfg.n_chirps // 2 - 2:cfg.n_chirps // 2 + 3, :] = False
            noise.append(p[mask].mean())
        meas = 10 * np.log10((np.mean(peak) - np.mean(noise)) / np.mean(noise)) - snr_in
        # largest single complex tone (dBFS of the ADC range) before the 16-bit corner-turn word saturates
        cg = fxp.window_table(cfg.win_range, N, 15).sum() / 32768.0
        full_scale_peak = 2047 * (1 << cfg.frac_bits) * cg / (1 << sh)
        headroom_db = 20 * np.log10(32767.0 / full_scale_peak)
        wd = fxp.window_table(cfg.win_doppler, cfg.n_chirps, 15) / 32768.0
        noise_sigma_lsb = np.sqrt(np.mean(noise) / (2 * (wd ** 2).sum()))
        shift_rows.append(dict(rng_shift=sh, processing_gain_measured_db=float(meas), loss_vs_analytic_db=float(meas - pg),
                               corner_turn_noise_sigma_lsb=float(noise_sigma_lsb),
                               tone_headroom_dbfs=float(headroom_db)))
        print(f"rng_shift={sh}: processing gain {meas:.2f} dB (analytic {pg:.2f}) loss {meas-pg:+.3f} dB; "
              f"full-scale-tone headroom {headroom_db:+.1f} dB; noise sigma in corner-turn word {noise_sigma_lsb:.2f} LSB")

    (RES / "fft_precision.json").write_text(json.dumps(dict(grid=grid, rng_shift=shift_rows, processing_gain_analytic_db=pg), indent=1) + "\n")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for frac in FRAC_LIST:
        sel = [g for g in grid if g["frac_bits"] == frac]
        axs[0].plot([g["tw_w"] for g in sel], [g["noise_sqnr_db"] for g in sel], "o-", label=f"{frac} fractional bit(s)")
        axs[1].plot([g["tw_w"] for g in sel], [g["tone_sqnr_db"] for g in sel], "o-", label=f"{frac} fractional bit(s)")
    axs[0].set_title("ADC-noise input: FFT SQNR\n(arithmetic error vs exact FFT)", fontsize=10)
    axs[1].set_title("Full-scale tone: FFT SQNR", fontsize=10)
    for ax in axs[:2]:
        ax.set_xlabel("twiddle word length [bit]")
        ax.set_ylabel("SQNR [dB]")
        ax.grid(True, alpha=0.3)
        ax.axvline(16, color="0.6", ls=":", lw=1)
        ax.legend(fontsize=8)
    axs[2].plot([r["rng_shift"] for r in shift_rows], [r["loss_vs_analytic_db"] for r in shift_rows], "s-", color="tab:red", label="processing-gain loss")
    axs[2].set_xlabel("rng_shift (corner-turn word scaling)")
    axs[2].set_ylabel("loss vs analytic processing gain [dB]", color="tab:red")
    ax2 = axs[2].twinx()
    ax2.plot([r["rng_shift"] for r in shift_rows], [r["tone_headroom_dbfs"] for r in shift_rows], "o--", color="tab:blue")
    ax2.set_ylabel("full-scale-tone headroom [dB]", color="tab:blue")
    axs[2].set_title("Corner-turn word: loss vs headroom\n(design point rng_shift = 6)", fontsize=10)
    axs[2].grid(True, alpha=0.3)
    fig.savefig(FIG / "fft_precision.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
