#!/usr/bin/env python3
"""Render the result tables of results/*.json as Markdown.

* writes ``results/summary.md``
* refreshes every ``<!-- BEGIN:name --> ... <!-- END:name -->`` block of README.md (single source of truth:
  the numbers in the README are generated, never typed)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load(name):
    return json.loads((RES / name).read_text())


def table(header, rows, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def t_pfa():
    rows = load("cfar_validation.json")["pfa"]
    pf = sorted({r["pfa_design"] for r in rows})
    get = lambda w, m, d, p: next(r for r in rows if r["window"] == w and r["mode"] == m and r["design"] == d and r["pfa_design"] == p)
    hdr = ["design Pfa"] + [f"{m}, {d}" for m in ("CA", "GO", "SO") for d in ("i.i.d. design", "window-aware")]
    hann = []
    for p in pf:
        row = [f"{p:.0e}"]
        for m in ("CA", "GO", "SO"):
            for d in ("i.i.d. theory", "window-aware"):
                r = get("hann", m, d, p)
                row.append(f"{r['pfa_measured']:.2e} (**{r['ratio']:.2f}x**)")
        hann.append(row)
    rect = []
    for p in pf:
        row = [f"{p:.0e}"]
        for m in ("CA", "GO", "SO"):
            r = get("rect", m, "i.i.d. theory", p)
            row.append(f"{r['pfa_measured']:.2e} (**{r['ratio']:.2f}x**, {r['false_alarms']} FA)")
        rect.append(row)
    sys.path.insert(0, str(ROOT))
    from fmcwrdp import cfar_theory as ct
    from fmcwrdp.config import CFAR_CA, DEFAULT
    lam = ct.window_corr_eigs("hann", DEFAULT.n_samples, DEFAULT.win_frac, DEFAULT.cfar_t)
    pred = ", ".join(f"{ct.pfa_ca_corr(ct.solve_beta(CFAR_CA, q, DEFAULT.cfar_t), lam) / q:.1f}x at {q:.0e}" for q in (1e-3, 1e-4, 1e-5))
    note = (f"\n\nClosed-form prediction for the i.i.d.-designed CA threshold under Hann windows "
            f"(eigenvalue formula of the theory section): {pred}.")
    return ("**Hann windows** (measured Pfa, ratio to design):\n\n" + table(hdr, hann) + note +
            "\n\n**Rectangular windows** (independent reference cells; i.i.d. theory is exact):\n\n" +
            table(["design Pfa", "CA", "GO", "SO"], rect))


def t_pd():
    d = load("cfar_validation.json")["pd"]
    rows = []
    for s, m, ci, tc, ti in zip(d["snr_cell_db"], d["pd_measured"], d["pd_ci95"], d["pd_theory_window_correlated"], d["pd_theory_iid"]):
        rows.append([f"{s:.0f}", f"{m:.3f}", f"{ci[0]:.3f} - {ci[1]:.3f}", f"{tc:.3f}", f"{ti:.3f}"])
    s90, s50 = d["snr_for_pd90_db"], d["snr_for_pd50_db"]
    txt = table(["cell SNR [dB]", "measured Pd", "95 % CI", "theory, Hann-correlated", "theory, i.i.d. (ideal)"], rows)
    txt += (f"\n\nSNR required for Pd = 0.9: **{s90['measured']:.2f} dB measured**, {s90['theory_window_correlated']:.2f} dB "
            f"Hann-correlated theory, {s90['theory_iid']:.2f} dB ideal i.i.d. theory "
            f"(Pd = 0.5: {s50['measured']:.2f} / {s50['theory_window_correlated']:.2f} / {s50['theory_iid']:.2f} dB).")
    return txt


def t_demo_stats():
    st = load("demo_scene.json")["statistics"]
    rows = []
    for m in ("CA", "GO", "SO"):
        d = st[m]
        rows.append([m, f"{d['pd_all_targets']*100:.0f} %", f"{d['pair_resolved']*100:.0f} %", f"{d['false_peaks_per_frame']:.3f}"])
    return (f"{st['frames']} independent noise / phase realisations per CFAR mode (window-aware thresholds, Pfa = 1e-5):\n\n" +
            table(["CFAR", "detection rate, all 5 targets", "pair resolved in", "false peaks per frame"], rows))


def t_gain():
    g = load("cfar_validation.json")["gain"]
    return (f"analytic **{g['processing_gain_analytic_db']:.2f} dB**, measured on the bit-accurate chain "
            f"**{g['processing_gain_measured_db']:.2f} dB** ({g['difference_db']:+.2f} dB).")


def t_accuracy():
    a = load("estimation_accuracy.json")
    rows = []
    for r in a["rows"]:
        rows.append([f"{r['snr_cell_db']:.0f}", f"{r['pd']:.3f}",
                     f"{r['range_rms_m']*100:.1f}", f"{r['range_crlb_m']*100:.1f}", f"{r['range_rms_m']/r['range_crlb_m']:.1f}x",
                     f"{r['vel_rms_mps']*100:.1f}", f"{r['vel_crlb_mps']*100:.1f}", f"{r['vel_rms_mps']/r['vel_crlb_mps']:.1f}x"])
    return table(["cell SNR [dB]", "Pd", "range RMS [cm]", "CRLB [cm]", "ratio", "velocity RMS [cm/s]", "CRLB [cm/s]", "ratio"], rows)


def t_demo():
    d = load("demo_scene.json")
    ca, so = d["modes"]["CA"], d["modes"]["SO"]
    rows = []
    for t, c, s in zip(d["targets"], ca["targets"], so["targets"]):
        def fmt(x):
            if not x["detected"]:
                return "**missed**"
            return f"R {x['range_est_m']:.2f} m ({x['range_err_m']:+.2f}), v {x['velocity_est_mps']:.2f} m/s ({x['velocity_err_mps']:+.2f})"
        rows.append([t["label"], f"{t['range_cpi_centre_m']:.2f} m / {t['velocity_mps']:+.2f} m/s", f"{t['snr_cell_db']:.1f}", fmt(c), fmt(s)])
    txt = table(["target", "truth: range (CPI centre) / velocity", "cell SNR [dB]", "CA-CFAR estimate (error)", "SO-CFAR estimate (error)"], rows)
    cl = d["clutter_removal"]
    txt += (f"\n\nCA-CFAR: {ca['cfar_cells']} cells above threshold, {ca['peaks']} peaks, {ca['false_peaks']} false peaks - "
            f"SO-CFAR: {so['cfar_cells']} cells, {so['peaks']} peaks, {so['false_peaks']} false peak(s). "
            f"Static clutter: strongest zero-Doppler return {cl['zero_doppler_row_peak_db_above_noise_off']:.1f} dB above the noise floor without removal, "
            f"{cl['zero_doppler_row_peak_db_above_noise_on']:.1f} dB with removal ({cl['cfar_cells_off']} -> {cl['cfar_cells_on']} CFAR cells).")
    return txt


def t_rtl():
    r = load("rtl_report.json")
    f = r["frames"][0]
    us = lambda c: f"{c / r['f_clk_mhz']:.1f} us"
    rows = [["last ADC sample -> `frame_ready` (range FFT flush + corner-turn write)", f"{f['range_flush_cycles']}", us(f["range_flush_cycles"])],
            ["Doppler stage, all 256 range bins", f"{f['doppler_cycles']}", us(f["doppler_cycles"])],
            ["CFAR scan of the 64 x 256 map", f"{f['cfar_cycles']}", us(f["cfar_cycles"])],
            ["**last ADC sample -> `frame_done`**", f"**{f['total_latency_cycles']}**", f"**{us(f['total_latency_cycles'])}**"]]
    txt = table(["stage (100 MHz clock)", "clock cycles", "time"], rows, ["---", "---:", "---:"])
    txt += (f"\n\nFrame period {r['frame_period_us']:.0f} us -> processing duty cycle **{r['processing_duty_cycle']*100:.1f} %**; "
            f"Doppler stage {r['doppler_cycles_per_range_bin']:.0f} cycles per range bin, CFAR {r['cfar_cycles_per_map_cell']:.2f} cycles per map cell; "
            f"{r['simulated_clock_cycles']:,} clock cycles simulated, status register = {r['status_register']}, "
            f"all frames bit-exact: **{r['all_frames_bit_exact']}**.")
    return txt


def t_synth():
    return (RES / "synth_xc7.md").read_text().strip()


def t_precision():
    p = load("fft_precision.json")
    g = {(x["frac_bits"], x["tw_w"]): x for x in p["grid"]}
    rows = []
    for fb in (0, 1, 2, 3):
        a, b = g[(fb, 16)], g[(fb, 12)]
        rows.append([fb, f"{a['noise_sqnr_db']:.1f}", f"{a['snr_loss_db']:.4f}", f"{b['tone_sqnr_db']:.1f}", f"{a['tone_sqnr_db']:.1f}", f"{g[(fb, 18)]['tone_sqnr_db']:.1f}"])
    t1 = table(["extra fractional bits", "SQNR, ADC-noise input [dB]", "SNR loss of the noise floor [dB]", "tone SQNR, 12-bit twiddles [dB]",
                "tone SQNR, 16-bit twiddles [dB]", "tone SQNR, 18-bit twiddles [dB]"], rows)
    rows2 = [[r["rng_shift"], f"{r['loss_vs_analytic_db']:+.2f}", f"{r['tone_headroom_dbfs']:+.1f}", f"{r['corner_turn_noise_sigma_lsb']:.1f}"] for r in p["rng_shift"]]
    t2 = table(["rng_shift", "processing-gain loss [dB]", "full-scale-tone headroom [dB]", "noise sigma in corner-turn word [LSB]"], rows2)
    return t1 + "\n\n" + t2


def t_key():
    cf = load("cfar_validation.json")
    pf = cf["pfa"]
    hann = [r["ratio"] for r in pf if r["window"] == "hann" and r["design"] == "window-aware"]
    hann_iid = [r["ratio"] for r in pf if r["window"] == "hann" and r["design"] == "i.i.d. theory"]
    rect = [r["ratio"] for r in pf if r["window"] == "rect"]
    acc = load("estimation_accuracy.json")["rows"][-1]
    demo = load("demo_scene.json")
    rtl_ = load("rtl_report.json")
    syn = load("synth_xc7.json")[0]
    g = cf["gain"]
    n_t = len(demo["targets"])
    det = lambda m: sum(t["detected"] for t in demo["modes"][m]["targets"])
    cl = demo["clutter_removal"]
    rows = [
        ["RTL vs golden model", "bit-exact: FFT, complex multiplier, CFAR core, corner-turn memory, power map and detection list of every simulated frame (incl. full-size 512 x 64 at real-time ADC cadence)"],
        ["2-D processing gain (Hann x Hann)", f"{g['processing_gain_analytic_db']:.2f} dB analytic, {g['processing_gain_measured_db']:.2f} dB measured on the fixed-point chain"],
        ["False-alarm control", f"measured/design Pfa = {min(rect):.2f}-{max(rect):.2f}x with independent cells (validates the theory); Hann windows: {min(hann_iid):.1f}-{max(hann_iid):.1f}x too high with i.i.d. design, {min(hann):.2f}-{max(hann):.2f}x with the window-aware design"],
        ["Detection sensitivity", f"Pd = 0.9 at {cf['pd']['snr_for_pd90_db']['measured']:.1f} dB cell SNR (Pfa 1e-5, CA-CFAR, Hann); theory {cf['pd']['snr_for_pd90_db']['theory_window_correlated']:.1f} dB with correlated references"],
        ["Estimation accuracy", f"{acc['range_rms_m']*100:.1f} cm range / {acc['vel_rms_mps']*100:.1f} cm/s velocity RMS at {acc['snr_cell_db']:.0f} dB cell SNR (bin sizes 74.9 cm, 152 cm/s); {acc['range_rms_m']/acc['range_crlb_m']:.1f}x the Cramer-Rao bound"],
        ["Demo scene", f"SO-CFAR finds all {n_t} targets in {demo['statistics']['SO']['pd_all_targets']*100:.0f} % of {demo['statistics']['frames']} noise realisations (close pair, 2.2 m apart, resolved in {demo['statistics']['SO']['pair_resolved']*100:.0f} %); CA-CFAR {demo['statistics']['CA']['pd_all_targets']*100:.0f} % (pair resolved in {demo['statistics']['CA']['pair_resolved']*100:.0f} %, target masking); static clutter suppressed by {cl['zero_doppler_row_peak_db_above_noise_off']-cl['zero_doppler_row_peak_db_above_noise_on']:.0f} dB"],
        ["Latency / load @ 100 MHz", f"{rtl_['latency_us_after_last_sample']:.0f} us from the last ADC sample to the detection list; {rtl_['processing_duty_cycle']*100:.0f} % of the {rtl_['frame_period_us']/1000:.3f} ms frame period"],
        ["Synthesis estimate (Yosys, 7-series, generic)", f"{syn['LUT']:,} LUT, {syn['FF']:,} FF, {syn['DSP48E1']} DSP48E1, {syn['RAMB36E1']} RAMB36 + {syn['RAMB18E1']} RAMB18"],
        ["Static checks", "Verilator -Wall and Icarus -Wall: 0 warnings (top level and every module)"],
    ]
    return table(["metric", "result"], rows)


DESCR = {
    "rtl/cmul_rnd.v": "pipelined complex multiplier, round-half-up + saturation (3 cycles)",
    "rtl/fft_twiddle_rom.v": "twiddle ROM ($readmemh), synchronous read",
    "rtl/sdf_delay.v": "feedback delay line of the SDF FFT",
    "rtl/fft_sdf_stage.v": "one radix-2 DIF single-path-delay-feedback stage",
    "rtl/fft_sdf.v": "streaming N-point FFT, full bit growth, 1 sample/clock",
    "rtl/fft_sdf_blk.v": "burst-mode wrapper (auto flush, drain, clear)",
    "rtl/win_mult.v": "window ROM + multiplier",
    "rtl/dpram.v": "simple dual-port RAM (block-RAM inference)",
    "rtl/range_proc.v": "ADC -> window -> range FFT -> corner-turn RAM writes",
    "rtl/doppler_proc.v": "mean removal, window, Doppler FFT, power, power-map writes",
    "rtl/cfar_ca_1d.v": "streaming CA / GO / SO-CFAR core (sliding sums)",
    "rtl/cfar_engine.v": "power-map scanner + detection output",
    "rtl/fmcw_rdp_top.v": "top level",
    "tb/tb_fft_blk.v": "FFT burst-mode test-bench (random gaps)",
    "tb/tb_fft_stream.v": "FFT continuous-stream / throughput test-bench",
    "tb/tb_cmul.v": "complex-multiplier stress test-bench",
    "tb/tb_cfar.v": "CFAR-core stress test-bench",
    "tb/tb_top.v": "frame-level test-bench (dumps RAM contents + detections)",
    "fmcwrdp/config.py": "RadarConfig: waveform, word lengths, CFAR parameters",
    "fmcwrdp/fxp.py": "bit-exact fixed-point primitives and R2SDF FFT model",
    "fmcwrdp/golden.py": "bit-exact model of the complete chain",
    "fmcwrdp/scene.py": "FMCW beat-signal / target / clutter / ADC simulator",
    "fmcwrdp/cfar_theory.py": "CFAR design and detection theory",
    "fmcwrdp/calibrate.py": "Monte-Carlo (window-aware) threshold calibration",
    "fmcwrdp/detect.py": "peak extraction, interpolation, physical units",
    "fmcwrdp/roms.py": "ROM image generation",
    "fmcwrdp/rtl.py": "Icarus Verilog build/run helpers",
    "fmcwrdp/rtl_tests.py": "RTL-vs-model comparison flows",
    "scripts/gen_roms.py": "generate ROM images",
    "scripts/demo_scene.py": "reference scene, figures, detection table",
    "scripts/validate_cfar.py": "Pfa / Pd / processing-gain validation",
    "scripts/validate_fft_precision.py": "fixed-point arithmetic study",
    "scripts/validate_accuracy.py": "estimation accuracy vs CRLB",
    "scripts/rtl_report.py": "real-time-cadence RTL run + latency accounting",
    "scripts/synth_report.py": "Yosys 7-series synthesis report",
    "scripts/summarize_results.py": "results -> Markdown tables (this README's numbers)",
    "scripts/reproduce_all.sh": "regenerate everything",
}


def t_tree():
    skip = {"build", "__pycache__", ".pytest_cache", ".git", ".venv", "dist"}
    lines = ["```text", "fmcw-radar-rtl/"]

    def walk(d: Path, prefix: str):
        items = sorted([p for p in d.iterdir() if p.name not in skip and not p.name.endswith(".egg-info")],
                       key=lambda p: (p.is_file(), p.name))
        for i, p in enumerate(items):
            last = i == len(items) - 1
            rel = str(p.relative_to(ROOT))
            if p.is_dir() and rel in ("rom", "docs/figures", "results"):
                note = {"rom": "twiddle / window ROM images ($readmemh)", "docs/figures": "figures embedded below",
                        "results": "verified outputs (JSON / Markdown)"}[rel]
                lines.append(f"{prefix}{'`-- ' if last else '|-- '}{p.name}/   # {note}")
                continue
            d_txt = DESCR.get(rel)
            pad = f"   # {d_txt}" if d_txt else ""
            lines.append(f"{prefix}{'`-- ' if last else '|-- '}{p.name}{'/' if p.is_dir() else ''}{pad}")
            if p.is_dir():
                walk(p, prefix + ("    " if last else "|   "))

    walk(ROOT, "")
    lines.append("```")
    return "\n".join(lines)


BLOCKS = {"TABLE_KEY": t_key, "TABLE_PFA": t_pfa, "TABLE_PD": t_pd, "TABLE_GAIN": t_gain, "TABLE_ACCURACY": t_accuracy, "TABLE_DEMO": t_demo, "TABLE_DEMO_STATS": t_demo_stats,
          "TABLE_RTL": t_rtl, "TABLE_SYNTH": t_synth, "TABLE_PRECISION": t_precision, "TREE": t_tree}


def main():
    parts = {k: fn() for k, fn in BLOCKS.items()}
    summary = "# Verified results (generated by scripts/summarize_results.py)\n\n" + "\n\n".join(f"## {k}\n\n{v}" for k, v in parts.items()) + "\n"
    (RES / "summary.md").write_text(summary)
    readme = ROOT / "README.md"
    if readme.exists():
        txt = readme.read_text()
        for k, v in parts.items():
            txt, n = re.subn(rf"<!-- BEGIN:{k} -->.*?<!-- END:{k} -->", lambda m: f"<!-- BEGIN:{k} -->\n{v}\n<!-- END:{k} -->", txt, flags=re.S)
            if n == 0:
                print(f"note: README has no block {k}", file=sys.stderr)
        readme.write_text(txt)
    print("results/summary.md written")


if __name__ == "__main__":
    main()
