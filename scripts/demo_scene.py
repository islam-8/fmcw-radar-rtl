#!/usr/bin/env python3
"""Reference scene: small UAV-like targets, a closely spaced pair, static clutter and DC offset.

Runs the bit-accurate chain (identical, bit for bit, to the RTL - see tests/test_rtl_top.py) with CA- and
SO-CFAR, reduces CFAR cells to target estimates and writes
    docs/figures/rd_map.png          range-Doppler maps with detections (CA vs SO)
    docs/figures/cfar_masking.png    range profile through the pair: thresholds of CA vs SO
    docs/figures/clutter_removal.png static-clutter removal on / off
    results/demo_scene.json          estimates, errors, detection statistics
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

from fmcwrdp import calibrate, detect, golden, scene  # noqa: E402
from fmcwrdp.config import CFAR_CA, CFAR_GO, CFAR_MODE_NAMES, CFAR_SO, DEFAULT  # noqa: E402

SEED = 2026
SIGMA = 4.0
DC = (30.0, -20.0)
FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"


def run(cfg, adc, targets, alphas):
    r = golden.process_frame(cfg, adc[0], adc[1], alphas)
    est = detect.extract_targets(cfg, r.rd_pwr, r.det_mask, r.thr)
    pairs = detect.match_targets(targets, est)
    return r, est, pairs


def db_map(cfg, pwr):
    floor = np.median(pwr[np.isfinite(pwr)])
    return 10.0 * np.log10(np.maximum(pwr, 1.0) / floor)


def draw_map(ax, cfg, r, est, targets, title, vmax=None):
    extent = [-0.5 * cfg.range_res, (cfg.n_rbins - 0.5) * cfg.range_res,
              (-cfg.n_chirps / 2 - 0.5) * cfg.vel_res, (cfg.n_chirps / 2 - 0.5) * cfg.vel_res]
    im = ax.imshow(db_map(cfg, r.rd_pwr), origin="lower", aspect="auto", extent=extent, cmap="viridis",
                   vmin=-3, vmax=vmax or 36)
    dd, rr = np.nonzero(r.det_mask)
    ax.scatter(rr * cfg.range_res, (dd - cfg.n_chirps / 2) * cfg.vel_res, s=34, facecolors="none",
               edgecolors="red", linewidths=0.8, label="CFAR cells")
    offsets = {"pair-1": (-30, -13), "pair-2": (6, -13)}
    for t in targets:
        ax.plot(t.range_m, t.velocity_mps, marker="+", color="white", ms=6, mew=1.0, ls="none")
        ax.annotate(t.label, (t.range_m, t.velocity_mps), color="white", fontsize=7,
                    xytext=offsets.get(t.label, (5, 5)), textcoords="offset points")
    ax.set_xlabel("range [m]")
    ax.set_ylabel("radial velocity [m/s]  (+ receding)")
    ax.set_title(title, fontsize=10)
    return im


def monte_carlo(cfg0, targets, clutter, frames=100, seed0=7000):
    """Detection statistics of the reference scene over independent noise / phase realisations (CA, GO, SO)."""
    stats = {"frames": frames}
    for mode in (CFAR_CA, CFAR_GO, CFAR_SO):
        cfg = cfg0.with_(cfar_mode=mode)
        alphas = calibrate.calibrated_alphas(cfg)
        hits = np.zeros(len(targets))
        pair = fp = 0
        for f in range(frames):
            rng = np.random.default_rng(seed0 + f)
            adc = scene.synth_frame(cfg, targets + clutter, SIGMA, rng, dc=DC)
            _, est, pairs = run(cfg, adc, targets, alphas)
            found = [j is not None for _, j in pairs]
            hits += found
            pair += int(found[3] and found[4])
            fp += len(est) - sum(found)
        stats[CFAR_MODE_NAMES[mode]] = {
            "pd_per_target": {t.label: float(h / frames) for t, h in zip(targets, hits)},
            "pd_all_targets": float(hits.sum() / (frames * len(targets))),
            "pair_resolved": pair / frames, "false_peaks_per_frame": fp / frames}
    return stats


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    cfg0 = DEFAULT
    targets = scene.demo_targets()
    clutter = scene.demo_clutter()
    rng = np.random.default_rng(SEED)
    adc = scene.synth_frame(cfg0, targets + clutter, SIGMA, rng, dc=DC)

    out = {"config": cfg0.summary(), "noise_sigma_lsb": SIGMA, "dc_offset_lsb": list(DC), "seed": SEED,
           "pfa_design": cfg0.pfa, "targets": [], "modes": {}}
    pg = cfg0.processing_gain_db()
    for t in targets:
        out["targets"].append({"label": t.label, "range_m": t.range_m, "velocity_mps": t.velocity_mps,
                               "range_cpi_centre_m": round(scene.reference_range(cfg0, t), 3),
                               "snr_in_db": t.snr_db, "snr_cell_db": t.snr_db + pg})
    results = {}
    for mode in (CFAR_CA, CFAR_SO):
        cfg = cfg0.with_(cfar_mode=mode)
        alphas = calibrate.calibrated_alphas(cfg)
        r, est, pairs = run(cfg, adc, targets, alphas)
        results[mode] = (cfg, alphas, r, est, pairs)
        rows = []
        for i, j in pairs:
            t = targets[i]
            if j is None:
                rows.append({"label": t.label, "detected": False})
            else:
                e = est[j]
                rows.append({"label": t.label, "detected": True, "range_est_m": round(e.range_m, 3),
                             "velocity_est_mps": round(e.velocity_mps, 3),
                             "range_err_m": round(e.range_m - scene.reference_range(cfg, t), 3),
                             "velocity_err_mps": round(e.velocity_mps - t.velocity_mps, 3),
                             "margin_over_threshold_db": round(e.snr_db, 2)})
        matched = {j for _, j in pairs if j is not None}
        out["modes"][CFAR_MODE_NAMES[mode]] = {
            "alpha_full": alphas[0] / (1 << cfg.alpha_f), "alpha_edge": alphas[1] / (1 << cfg.alpha_f),
            "cfar_cells": int(len(r.detections)), "peaks": len(est), "false_peaks": len(est) - len(matched),
            "targets": rows}

    print("Monte Carlo over 100 frames (CA / GO / SO) ...", flush=True)
    out["statistics"] = monte_carlo(cfg0, targets, clutter)
    for name, st in out["statistics"].items():
        if name != "frames":
            print(f"  {name}: Pd(all) {st['pd_all_targets']:.3f}  pair resolved {st['pair_resolved']:.2f}  false peaks/frame {st['false_peaks_per_frame']:.3f}")

    # ---- clutter removal on / off (CA) ----------------------------------------------------------------
    cfg_ca = results[CFAR_CA][0]
    cfg_off = cfg_ca.with_(clutter_en=False)
    r_off = golden.process_frame(cfg_off, adc[0], adc[1], calibrate.calibrated_alphas(cfg_off))
    r_on = results[CFAR_CA][2]
    dc_row = cfg_ca.n_chirps // 2
    noise = np.median(r_on.rd_pwr)
    out["clutter_removal"] = {
        "zero_doppler_row_peak_db_above_noise_off": float(10 * np.log10(r_off.rd_pwr[dc_row].max() / noise)),
        "zero_doppler_row_peak_db_above_noise_on": float(10 * np.log10(max(r_on.rd_pwr[dc_row].max(), 1) / noise)),
        "cfar_cells_off": int(len(r_off.detections)), "cfar_cells_on": int(len(r_on.detections))}

    # ---- figures ------------------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, mode in zip(axs, (CFAR_CA, CFAR_SO)):
        cfg, alphas, r, est, pairs = results[mode]
        im = draw_map(ax, cfg, r, est, targets,
                      f"{CFAR_MODE_NAMES[mode]}-CFAR, Pfa={cfg.pfa:g}  ({len(r.detections)} cells above threshold)")
    axs[0].legend(loc="lower right", fontsize=8)
    fig.colorbar(im, ax=axs, label="power above median noise floor [dB]", pad=0.01)
    fig.suptitle("Range-Doppler map (bit-accurate fixed-point chain, static-clutter removal on)", fontsize=11)
    fig.savefig(FIG / "rd_map.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (cfg, r, name) in zip(axs, ((cfg_off, r_off, "clutter removal OFF"), (cfg_ca, r_on, "clutter removal ON"))):
        im = draw_map(ax, cfg, r, [], [], f"{name}  ({len(r.detections)} CFAR cells)", vmax=60)
    fig.colorbar(im, ax=axs, label="power above median noise floor [dB]", pad=0.01)
    fig.suptitle("Static clutter (zero-Doppler line) and TX-RX leakage, CA-CFAR", fontsize=11)
    fig.savefig(FIG / "clutter_removal.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # masking figure: profile through the Doppler row of the pair
    pair_d = int(round(3.0 / cfg_ca.vel_res)) + cfg_ca.n_chirps // 2
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(cfg_ca.n_rbins) * cfg_ca.range_res
    pw = results[CFAR_CA][2].rd_pwr[pair_d].astype(float)
    ax.semilogy(x, pw, color="0.25", lw=1.0, label="power |X|$^2$ (Doppler bin of the pair)")
    for mode, col in ((CFAR_CA, "tab:red"), (CFAR_SO, "tab:green")):
        r = results[mode][2]
        thr = np.where(r.thr[pair_d] > 0, r.thr[pair_d], np.nan).astype(float)
        ax.semilogy(x, thr, color=col, lw=1.4, label=f"{CFAR_MODE_NAMES[mode]}-CFAR threshold")
        dets = np.nonzero(r.det_mask[pair_d])[0]
        ax.scatter(dets * cfg_ca.range_res, pw[dets], color=col, s=38, zorder=5)
    for t in targets[3:5]:
        ax.axvline(t.range_m, color="tab:blue", ls=":", lw=1)
    ax.set_xlim(70, 110)
    ax.set_xlabel("range [m]")
    ax.set_ylabel("power [LSB$^2$]")
    ax.set_title("Target masking: the twin target sits in the training cells of CA-CFAR (SO-CFAR recovers it)", fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(FIG / "cfar_masking.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    (RES / "demo_scene.json").write_text(json.dumps(out, indent=1) + "\n")
    # console summary
    for name, m in out["modes"].items():
        print(f"[{name}-CFAR] alpha {m['alpha_full']:.3f}/{m['alpha_edge']:.3f}  cells {m['cfar_cells']}  "
              f"peaks {m['peaks']}  false peaks {m['false_peaks']}")
        for t in m["targets"]:
            if t["detected"]:
                print(f"    {t['label']:7s} R {t['range_est_m']:8.2f} m ({t['range_err_m']:+.2f})  "
                      f"v {t['velocity_est_mps']:7.2f} m/s ({t['velocity_err_mps']:+.2f})  margin {t['margin_over_threshold_db']:.1f} dB")
            else:
                print(f"    {t['label']:7s} NOT DETECTED")
    print("clutter removal:", out["clutter_removal"])


if __name__ == "__main__":
    main()
