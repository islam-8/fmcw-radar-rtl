#!/usr/bin/env python3
"""CFAR validation on the bit-accurate fixed-point chain.

  pfa   measured false-alarm probability vs design (CA / GO / SO; Hann and rectangular range windows;
        i.i.d.-theory threshold vs window-aware calibrated threshold)
  pd    detection probability vs cell SNR for bin-centred targets, against closed-form / Monte-Carlo theory
  gain  measured 2-D processing gain vs the analytic value

Outputs: results/cfar_validation.json, docs/figures/cfar_pfa.png, docs/figures/cfar_pd.png
Usage:   python scripts/validate_cfar.py [pfa] [pd] [gain]     (default: all)
"""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmcwrdp import calibrate as cal  # noqa: E402
from fmcwrdp import cfar_theory as ct  # noqa: E402
from fmcwrdp import golden, scene  # noqa: E402
from fmcwrdp.config import CFAR_CA, CFAR_GO, CFAR_MODE_NAMES, CFAR_SO, DEFAULT  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
RESULT_FILE = RES / "cfar_validation.json"
SEED_MEAS = 31415
PFA_LIST = (1e-2, 1e-3, 1e-4)
N_FRAMES_PFA = 700


def poisson_ci(k: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else stats.chi2.ppf(alpha / 2, 2 * k) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return lo, hi


def load():
    return json.loads(RESULT_FILE.read_text()) if RESULT_FILE.exists() else {}


def save(d):
    RES.mkdir(exist_ok=True)
    RESULT_FILE.write_text(json.dumps(d, indent=1) + "\n")


# ------------------------------------------------------------------------------------------ Pfa
def experiment_pfa():
    out = []
    t0 = time.time()
    for window in ("hann", "rect"):
        base = DEFAULT.with_(win_range=window, win_doppler=window)
        maps = list(cal.noise_power_maps(base, N_FRAMES_PFA, SEED_MEAS))
        rows = cal.usable_rows(base)
        p, m = base.cfar_p, base.n_rbins
        for pfa in PFA_LIST:
            for mode in (CFAR_CA, CFAR_GO, CFAR_SO):
                cfg = base.with_(pfa=pfa, cfar_mode=mode)
                designs = {"i.i.d. theory": ct.alphas_for(cfg)}
                if window == "hann":
                    designs["window-aware"] = cal.calibrated_alphas(cfg)
                for name, al in designs.items():
                    fa = cells = 0
                    for pw in maps:
                        _, _, det = golden.cfar_stage(cfg, pw, al[0], al[1])
                        d = det[rows][:, p:m - p]
                        fa += int(d.sum())
                        cells += d.size
                    lo, hi = poisson_ci(fa)
                    out.append(dict(window=window, mode=CFAR_MODE_NAMES[mode], pfa_design=pfa, design=name,
                                    alpha_full=al[0] / (1 << cfg.alpha_f), false_alarms=fa, cells=cells,
                                    pfa_measured=fa / cells, ratio=fa / cells / pfa,
                                    ci95=[lo / cells, hi / cells]))
                    print(f"  {window:4s} {CFAR_MODE_NAMES[mode]} design {pfa:.0e} {name:14s} -> {fa/cells:.3e} "
                          f"(x{fa/cells/pfa:.2f}, {fa} FA)  [{time.time()-t0:.0f}s]", flush=True)
    return out


def plot_pfa(rows):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    colors = {"CA": "tab:blue", "GO": "tab:orange", "SO": "tab:green"}
    for ax, window, title in ((axs[0], "hann", "Hann range/Doppler windows (reference cells correlated)"),
                              (axs[1], "rect", "Rectangular windows (reference cells independent)")):
        ax.plot(PFA_LIST, PFA_LIST, "k-", lw=1, label="ideal (measured = design)")
        for mode in ("CA", "GO", "SO"):
            for design, ls, mfc in (("i.i.d. theory", "--", "none"), ("window-aware", "-", None)):
                sel = [r for r in rows if r["window"] == window and r["mode"] == mode and r["design"] == design]
                if not sel:
                    continue
                x = [r["pfa_design"] for r in sel]
                y = [r["pfa_measured"] for r in sel]
                lo = [r["pfa_measured"] - r["ci95"][0] for r in sel]
                hi = [r["ci95"][1] - r["pfa_measured"] for r in sel]
                ax.errorbar(x, y, yerr=[lo, hi], color=colors[mode], ls=ls, marker="o", ms=5,
                            mfc=mfc if mfc else colors[mode], capsize=2, lw=1.2,
                            label=f"{mode}, {design}" if window == "hann" else f"{mode}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("design Pfa")
        ax.set_title(title, fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    axs[0].set_ylabel("measured Pfa (interior cells, 95 % Poisson CI)")
    fig.suptitle("False-alarm probability of the fixed-point chain vs design (noise-only frames)", fontsize=11)
    fig.savefig(FIG / "cfar_pfa.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- Pd
def experiment_pd(frames_per_point: int = 150):
    cfg = DEFAULT                                   # Hann, CA-CFAR, Pfa = 1e-5
    alphas = cal.calibrated_alphas(cfg)
    beta = alphas[0] / (1 << cfg.alpha_f)
    lam = ct.window_corr_eigs(cfg.win_range, cfg.n_samples, cfg.win_frac, cfg.cfar_t)
    beta_iid = ct.solve_beta(CFAR_CA, cfg.pfa, cfg.cfar_t)
    pg = cfg.processing_gain_db()
    snr_cell = np.arange(9.0, 21.0, 1.0)
    rows_pool = np.array([2, 7, 12, 17, 22, 27, 37, 42, 47, 52, 57, 62])     # shifted Doppler rows, spacing >= 5, off DC
    p, m = cfg.cfar_p, cfg.n_rbins
    pd, ci = [], []
    t0 = time.time()
    for s_i, sc in enumerate(snr_cell):
        hit = trials = 0
        for f in range(frames_per_point):
            rng = np.random.default_rng(900000 + 1000 * s_i + f)
            rbins = rng.integers(p + 6, m - p - 6, size=rows_pool.size)
            rows = rng.permutation(rows_pool)
            cells = [(int(rbins[i]), int(rows[i]), sc - pg) for i in range(rows_pool.size)]
            ai, aq = scene.tone_frame(cfg, cells, 4.0, rng)
            r = golden.process_frame(cfg, ai, aq, alphas)
            hit += int(r.det_mask[rows, rbins].sum())
            trials += rows_pool.size
        pd.append(hit / trials)
        # exact (Clopper-Pearson) 95 % interval
        lo = float(stats.beta.ppf(0.025, hit, trials - hit + 1)) if hit > 0 else 0.0
        hi = float(stats.beta.ppf(0.975, hit + 1, trials - hit)) if hit < trials else 1.0
        ci.append([lo, hi])
        print(f"  cell SNR {sc:4.1f} dB: Pd = {hit/trials:.3f}  ({hit}/{trials})  [{time.time()-t0:.0f}s]", flush=True)
    th_iid = ct.pd_ca_swerling0(snr_cell, beta_iid, 2 * cfg.cfar_t)
    th_corr = ct.pd_ca_corr_mc(snr_cell, beta, lam, 2)

    def snr_at(curve, level):
        return float(np.interp(level, curve, snr_cell))

    return dict(snr_cell_db=snr_cell.tolist(), pd_measured=pd, pd_ci95=ci, pd_theory_iid=th_iid.tolist(),
                pd_theory_window_correlated=th_corr.tolist(), pfa_design=cfg.pfa, beta_calibrated=beta,
                beta_iid=beta_iid, processing_gain_db=pg, trials_per_point=int(frames_per_point * rows_pool.size),
                snr_for_pd90_db=dict(measured=snr_at(np.array(pd), 0.9), theory_window_correlated=snr_at(th_corr, 0.9),
                                     theory_iid=snr_at(th_iid, 0.9)),
                snr_for_pd50_db=dict(measured=snr_at(np.array(pd), 0.5), theory_window_correlated=snr_at(th_corr, 0.5),
                                     theory_iid=snr_at(th_iid, 0.5)))


def plot_pd(d):
    x = np.array(d["snr_cell_db"])
    pd = np.array(d["pd_measured"])
    ci = np.array(d["pd_ci95"])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(x, d["pd_theory_iid"], "k--", lw=1.2, label="theory: i.i.d. reference cells (ideal CA-CFAR)")
    ax.plot(x, d["pd_theory_window_correlated"], color="tab:red", lw=1.6,
            label="theory: Hann-correlated reference cells (ideal arithmetic)")
    ax.errorbar(x, pd, yerr=[pd - ci[:, 0], ci[:, 1] - pd], fmt="o", color="tab:blue", ms=5, capsize=2,
                label=f"measured, bit-accurate chain ({d['trials_per_point']} trials/pt)")
    ax.axhline(0.9, color="0.7", lw=0.8)
    ax.set_xlabel("post-processing cell SNR [dB]  (= input SNR/sample + %.1f dB processing gain)" % d["processing_gain_db"])
    ax.set_ylabel("probability of detection")
    ax.set_title(f"Pd vs SNR, CA-CFAR, design Pfa = {d['pfa_design']:g}, non-fluctuating target", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(FIG / "cfar_pd.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------- gain
def experiment_gain(frames: int = 40):
    cfg = DEFAULT
    pg = cfg.processing_gain_db()
    snr_in = -12.0
    r_bin, d_row = 100, 20
    peak, noise = [], []
    for f in range(frames):
        rng = np.random.default_rng(5150 + f)
        ai, aq = scene.tone_frame(cfg, [(r_bin, d_row, snr_in)], 4.0, rng)
        res = golden.process_frame(cfg, ai, aq)
        p = res.rd_pwr.astype(float)
        peak.append(p[d_row, r_bin])
        mask = np.ones_like(p, bool)
        mask[d_row - 3:d_row + 4, r_bin - 3:r_bin + 4] = False
        mask[cfg.n_chirps // 2 - 2:cfg.n_chirps // 2 + 3, :] = False
        noise.append(p[mask].mean())
    sig = np.mean(peak) - np.mean(noise)               # E[peak] = |signal|^2 + noise
    measured = 10 * np.log10(sig / np.mean(noise)) - snr_in
    return dict(snr_in_db=snr_in, processing_gain_analytic_db=pg, processing_gain_measured_db=float(measured),
                difference_db=float(measured - pg), frames=frames)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    selected = sys.argv[1:] or ["pfa", "pd", "gain"]
    data = load()
    if "pfa" in selected:
        print("Pfa experiment")
        data["pfa"] = experiment_pfa()
        plot_pfa(data["pfa"])
        save(data)
    if "pd" in selected:
        print("Pd experiment")
        data["pd"] = experiment_pd()
        plot_pd(data["pd"])
        save(data)
        print("  SNR for Pd=0.9:", data["pd"]["snr_for_pd90_db"])
    if "gain" in selected:
        print("Processing-gain experiment")
        data["gain"] = experiment_gain()
        save(data)
        print(" ", data["gain"])


if __name__ == "__main__":
    main()
