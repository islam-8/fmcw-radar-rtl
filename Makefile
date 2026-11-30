# FMCW radar range-Doppler / CFAR processor - developer entry points
PY       ?= python3
RTL_SRC  := rtl/cmul_rnd.v rtl/fft_twiddle_rom.v rtl/sdf_delay.v rtl/fft_sdf_stage.v rtl/fft_sdf.v rtl/fft_sdf_blk.v \
            rtl/win_mult.v rtl/dpram.v rtl/range_proc.v rtl/doppler_proc.v rtl/cfar_ca_1d.v rtl/cfar_engine.v rtl/fmcw_rdp_top.v
LINT_MODS := cmul_rnd fft_sdf fft_sdf_blk win_mult range_proc doppler_proc cfar_ca_1d cfar_engine

.PHONY: help roms test test-fast lint synth results rtl-report clean dist

help:
	@echo "make roms        regenerate the twiddle / window ROM images in rom/"
	@echo "make test        full regression: model tests + bit-exact RTL simulation (needs iverilog)"
	@echo "make test-fast   same without the full-size (512 x 64) frame simulation"
	@echo "make lint        Verilator -Wall + Icarus -Wall on all RTL"
	@echo "make synth       Yosys 7-series synthesis -> results/synth_xc7.{json,md}"
	@echo "make rtl-report  real-time-cadence RTL run, latency accounting -> results/rtl_report.json"
	@echo "make results     regenerate every figure / metric (about 15 min)"
	@echo "make dist        build a release zip of the repository"

roms:
	$(PY) scripts/gen_roms.py

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

lint:
	verilator --lint-only -Wall --top-module fmcw_rdp_top $(RTL_SRC)
	@for m in $(LINT_MODS); do echo "lint $$m"; verilator --lint-only -Wall --top-module $$m $(RTL_SRC) || exit 1; done
	iverilog -g2012 -Wall -s fmcw_rdp_top -o /dev/null $(RTL_SRC)
	@echo "RTL lint clean"

synth:
	$(PY) scripts/synth_report.py

rtl-report:
	$(PY) scripts/rtl_report.py

results:
	sh scripts/reproduce_all.sh

clean:
	rm -rf build .pytest_cache fmcwrdp/__pycache__ tests/__pycache__ scripts/__pycache__

dist:
	cd .. && zip -qr fmcw-radar-rtl.zip fmcw-radar-rtl -x 'fmcw-radar-rtl/build/*' 'fmcw-radar-rtl/.git/*' '*/__pycache__/*' '*/.pytest_cache/*'
