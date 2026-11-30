#!/usr/bin/env python3
"""Yosys synthesis for Xilinx 7-series (generic mapping, no place & route) -> resource utilisation report.

Runs ``synth_xilinx -family xc7 -flatten`` for the whole design and for the three processing stages.
Output: results/synth_xc7.json and results/synth_xc7.md.   Requires `yosys` on PATH.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "synth"
RTL_FILES = ["cmul_rnd", "fft_twiddle_rom", "sdf_delay", "fft_sdf_stage", "fft_sdf", "fft_sdf_blk", "win_mult",
             "dpram", "range_proc", "doppler_proc", "cfar_ca_1d", "cfar_engine", "fmcw_rdp_top"]
BLOCKS = [("whole design (fmcw_rdp_top)", "fmcw_rdp_top"), ("range stage (window + 512-pt FFT)", "range_proc"),
          ("Doppler stage (mean, window, 64-pt FFT, power)", "doppler_proc"), ("CFAR scan engine", "cfar_engine")]


def synth(top: str) -> dict:
    BUILD.mkdir(parents=True, exist_ok=True)
    ys = BUILD / f"{top}.ys"
    stat = BUILD / f"{top}.stat.txt"
    srcs = " ".join(f"rtl/{f}.v" for f in RTL_FILES)
    ys.write_text(f"read_verilog -sv {srcs}\nhierarchy -check -top {top}\n"
                  f"synth_xilinx -family xc7 -top {top} -flatten\ntee -o {stat} stat\n")
    subprocess.run(["yosys", "-q", "-l", str(BUILD / f"{top}.log"), str(ys)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cells = {}
    for m in re.finditer(r"^\s+([A-Z][A-Za-z0-9_$]+)\s+(\d+)\s*$", stat.read_text(), re.M):
        cells[m.group(1)] = int(m.group(2))
    lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT[1-6]", k))
    ff = sum(v for k, v in cells.items() if k in ("FDRE", "FDSE", "FDCE", "FDPE"))
    return dict(top=top, LUT=lut, FF=ff, CARRY4=cells.get("CARRY4", 0), DSP48E1=cells.get("DSP48E1", 0),
                RAMB36E1=cells.get("RAMB36E1", 0), RAMB18E1=cells.get("RAMB18E1", 0),
                LUTRAM_RAM32M=cells.get("RAM32M", 0), LUTRAM_RAM64M=cells.get("RAM64M", 0),
                MUXF7=cells.get("MUXF7", 0), MUXF8=cells.get("MUXF8", 0), raw=cells)


def main():
    if shutil.which("yosys") is None:
        sys.exit("yosys not found (apt install yosys)")
    rows = []
    for label, top in BLOCKS:
        print(f"synthesising {top} ...", flush=True)
        r = synth(top)
        r["block"] = label
        rows.append(r)
        print(f"  LUT {r['LUT']}  FF {r['FF']}  DSP48E1 {r['DSP48E1']}  RAMB36 {r['RAMB36E1']}  RAMB18 {r['RAMB18E1']}  "
              f"CARRY4 {r['CARRY4']}  RAM32M/RAM64M {r['LUTRAM_RAM32M']}/{r['LUTRAM_RAM64M']}")
    (ROOT / "results" / "synth_xc7.json").write_text(json.dumps(rows, indent=1) + "\n")
    md = ["| Block | LUT | FF | DSP48E1 | RAMB36 | RAMB18 | LUTRAM (RAM32M/RAM64M) | CARRY4 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['block']} | {r['LUT']} | {r['FF']} | {r['DSP48E1']} | {r['RAMB36E1']} | {r['RAMB18E1']} | "
                  f"{r['LUTRAM_RAM32M']}/{r['LUTRAM_RAM64M']} | {r['CARRY4']} |")
    (ROOT / "results" / "synth_xc7.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
