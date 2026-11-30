#!/bin/sh
# Regenerate every verified result, figure and report of this repository (about 12-15 minutes on one core).
# Requires: python3 (numpy, scipy, matplotlib, pytest), iverilog, verilator, yosys.
set -e
cd "$(dirname "$0")/.."

echo "== 1/8  ROM images up to date?";           python3 scripts/gen_roms.py > /dev/null && git diff --quiet -- rom 2>/dev/null || true
echo "== 2/8  lint (Verilator -Wall)";            make lint
echo "== 3/8  regression (pytest, incl. full-size RTL simulation)"; python3 -m pytest -q
echo "== 4/8  demo scene figures";                python3 scripts/demo_scene.py
echo "== 5/8  CFAR validation (Pfa, Pd, gain)";   python3 scripts/validate_cfar.py
echo "== 6/8  FFT precision study";               python3 scripts/validate_fft_precision.py
echo "== 7/8  estimation accuracy vs CRLB";       python3 scripts/validate_accuracy.py
echo "== 8/8  real-time RTL run + synthesis";     python3 scripts/rtl_report.py && python3 scripts/synth_report.py
echo "all results regenerated in results/ and docs/figures/"
