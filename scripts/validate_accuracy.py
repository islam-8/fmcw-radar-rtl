#!/usr/bin/env python3
"""Range / velocity estimation accuracy of the full chain vs cell SNR, compared with the Cramer-Rao bound.

Random off-grid targets (range 20..170 m, |velocity| 4..40 m/s, random phase) are synthesised with the
physical FMCW model, processed by the bit-accurate chain, detected (CA-CFAR, Pfa 1e-5, window-aware
threshold), reduced to peaks and refined with the exact Hann amplitude-ratio interpolator (+ range-Doppler
coupling compensation).  Range errors are referred to the target range at the centre of the CPI.  The RMS error of the detected targets is compared with the CRLB of an unbiased
frequency estimator using all N x N_D samples:

    var(f_r) = 6 / ((2 pi)^2 rho N_D N (N^2 - 1))      [cycles/sample]   -> sigma_R = sigma(f_r) N dR
    var(f_d) = 6 / ((2 pi)^2 rho N N_D (N_D^2 - 1))    [cycles/chirp]    -> sigma_v = sigma(f_d) N_D dv

Outputs: results/estimation_accuracy.json, docs/figures/estimation_accuracy.png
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

from fmcwrdp import calibrate as cal  # noqa: E402
from fmcwrdp import detect, golden, scene  # noqa: E402
from fmcwrdp.config import DEFAULT  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SNR_CELL = (14.0, 17.0, 20.0, 23.0, 26.0, 29.0)
FRAMES = 150
N_TARGETS = 6


def crlb(cfg, snr_cell_db):
    rho = 10 ** ((snr_cell_db - cfg.processing_gain_db()) / 10.0)
    n, nd = cfg.n_samples, cfg.n_chirps
    var_fr = 6.0 / ((2 * np.pi) ** 2 * rho * nd * n * (n * n - 1))
    var_fd = 6.0 / ((2 * np.pi) ** 2 * rho * n * nd * (nd * nd - 1))
    return float(np.sqrt(var_fr) * n * cfg.range_res), float(np.sqrt(var_fd) * nd * cfg.vel_res)


def random_targets(cfg, rng, snr_in):
    """N_TARGETS targets, mutually separated by > 10 m in range or > 10 m/s in velocity."""
    out = []
    while len(out) < N_TARGETS:
        r = rng.uniform(20.0, 170.0)
        v = rng.uniform(4.0, 40.0) * rng.choice([-1.0, 1.0])
        if all(abs(r - t.range_m) > 10.0 or abs(v - t.velocity_mps) > 10.0 for t in out):
            out.append(scene.Target(r, v, snr_in))
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = DEFAULT
    alphas = cal.calibrated_alphas(cfg)
    pg = cfg.processing_gain_db()
    rows = []
    for si, snr in enumerate(SNR_CELL):
        er, ev, det, tot = [], [], 0, 0
        for f in range(FRAMES):
            rng = np.random.default_rng(424200 + 1000 * si + f)
            tg = random_targets(cfg, rng, snr - pg)
            ai, aq = scene.synth_frame(cfg, tg, 4.0, rng)
            res = golden.process_frame(cfg, ai, aq, alphas)
            est = detect.extract_targets(cfg, res.rd_pwr, res.det_mask, res.thr)
            for i, j in detect.match_targets(tg, est, 3.0, 4.0):
                tot += 1
                if j is not None:
                    det += 1
                    er.append(est[j].range_m - scene.reference_range(cfg, tg[i]))
                    ev.append(est[j].velocity_mps - tg[i].velocity_mps)
        er, ev = np.array(er), np.array(ev)
        cr, cv = crlb(cfg, snr)
        rows.append(dict(snr_cell_db=snr, targets=tot, detected=det, pd=det / tot,
                         range_bias_m=float(er.mean()), range_rms_m=float(np.sqrt((er ** 2).mean())),
                         range_std_m=float(er.std()), range_crlb_m=cr,
                         vel_bias_mps=float(ev.mean()), vel_rms_mps=float(np.sqrt((ev ** 2).mean())),
                         vel_std_mps=float(ev.std()), vel_crlb_mps=cv))
        r = rows[-1]
        print(f"cell SNR {snr:4.1f} dB: Pd {r['pd']:.3f} | range bias {r['range_bias_m']*100:+.1f} cm rms {r['range_rms_m']*100:.1f} cm "
              f"(CRLB {cr*100:.1f} cm) | velocity bias {r['vel_bias_mps']*100:+.1f} cm/s rms {r['vel_rms_mps']*100:.1f} cm/s (CRLB {cv*100:.1f} cm/s)", flush=True)

    (RES / "estimation_accuracy.json").write_text(json.dumps(dict(trials_per_point=FRAMES * N_TARGETS, rows=rows,
                                                                  range_res_m=cfg.range_res, vel_res_mps=cfg.vel_res), indent=1) + "\n")
    x = [r["snr_cell_db"] for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axs[0].semilogy(x, [r["range_rms_m"] * 100 for r in rows], "o-", label="estimator RMS error")
    axs[0].semilogy(x, [r["range_crlb_m"] * 100 for r in rows], "k--", label="CRLB (ideal)")
    axs[0].axhline(cfg.range_res * 100, color="0.6", ls=":", label="range bin (0.75 m)")
    axs[0].set_ylabel("range error [cm]")
    axs[1].semilogy(x, [r["vel_rms_mps"] * 100 for r in rows], "o-", label="estimator RMS error")
    axs[1].semilogy(x, [r["vel_crlb_mps"] * 100 for r in rows], "k--", label="CRLB (ideal)")
    axs[1].axhline(cfg.vel_res * 100, color="0.6", ls=":", label="velocity bin (1.52 m/s)")
    axs[1].set_ylabel("velocity error [cm/s]")
    for ax in axs:
        ax.set_xlabel("post-processing cell SNR [dB]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Estimation accuracy of off-grid targets ({FRAMES*N_TARGETS} per SNR point, Hann + exact amplitude-ratio interpolation)", fontsize=10)
    fig.savefig(FIG / "estimation_accuracy.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
