#!/usr/bin/env python3
"""Real-time-cadence RTL run of the reference scene + latency / throughput accounting.

The demo scene (two frames, SO-CFAR, window-aware thresholds) is streamed into ``fmcw_rdp_top`` at the true
ADC cadence (one sample every 10 clocks of a 100 MHz clock = 10 MS/s, 64 us chirp period) and every RTL state
(corner-turn banks, range-Doppler power map, detection list) is compared bit-exactly with the golden model.

Output: results/rtl_report.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmcwrdp import calibrate, golden, scene  # noqa: E402
from fmcwrdp import rtl_tests as T  # noqa: E402
from fmcwrdp.config import CFAR_SO, DEFAULT  # noqa: E402

ADC_DIV = 10                       # 100 MHz / 10 = 10 MS/s
CHIRP_CYC = 6400                   # 64 us PRI at 100 MHz


def main():
    cfg = DEFAULT.with_(cfar_mode=CFAR_SO)
    alphas = calibrate.calibrated_alphas(cfg)
    rng = np.random.default_rng(2026)
    tg = scene.demo_targets() + scene.demo_clutter()
    fr = [scene.synth_frame(cfg, tg, 4.0, rng, dc=(30.0, -20.0)) for _ in range(2)]
    ai, aq = np.stack([f[0] for f in fr]), np.stack([f[1] for f in fr])
    print(f"streaming 2 frames at real-time cadence ({ADC_DIV} clk/sample, {CHIRP_CYC} clk/chirp) ...", flush=True)
    run = T.top_case(cfg, ai, aq, alphas, tag="report_realtime", adc_div=ADC_DIV, chirp_cyc=CHIRP_CYC)
    cmp = T.compare_top(cfg, ai, aq, run, alphas)
    f_clk = cfg.f_clk
    us = lambda c: c / f_clk * 1e6
    frames = []
    for ev, c in zip(run.frame_events, cmp["frames"]):
        frames.append(dict(
            frame=ev["f"], bit_exact=bool(c["ok_corner_turn"] and c["ok_rd_map"] and c["ok_detections"]),
            n_detections=c["n_detections"],
            range_flush_cycles=ev["frame_ready"] - ev["last_adc"],
            doppler_cycles=ev["dop_done"] - ev["frame_ready"],
            cfar_cycles=ev["frame_done"] - ev["dop_done"],
            total_latency_cycles=ev["frame_done"] - ev["last_adc"],
            total_latency_us=us(ev["frame_done"] - ev["last_adc"])))
    total = frames[0]["total_latency_cycles"]
    out = dict(adc_clocks_per_sample=ADC_DIV, chirp_period_clocks=CHIRP_CYC, f_clk_mhz=f_clk / 1e6,
               status_register=run.status, all_frames_bit_exact=cmp["all_ok"], frames=frames,
               frame_period_us=us(CHIRP_CYC * cfg.n_chirps),
               latency_us_after_last_sample=us(total),
               processing_duty_cycle=total / (CHIRP_CYC * cfg.n_chirps),
               doppler_cycles_per_range_bin=frames[0]["doppler_cycles"] / cfg.n_rbins,
               cfar_cycles_per_map_cell=frames[0]["cfar_cycles"] / (cfg.n_chirps * cfg.n_rbins),
               simulated_clock_cycles=run.cycles)
    (ROOT / "results" / "rtl_report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    assert cmp["all_ok"] and run.status == 0, "RTL does not match the golden model"


if __name__ == "__main__":
    main()
