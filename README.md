# FMCW Radar Range–Doppler Processor with CFAR — Verilog RTL and Bit-Exact Python Model

[![ci](https://github.com/islam-8/fmcw-radar-rtl/actions/workflows/ci.yml/badge.svg)](https://github.com/islam-8/fmcw-radar-rtl/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A complete, synthesizable **FMCW radar signal-processing chain** — from raw 12-bit I/Q ADC samples to CFAR detections — with
a **bit-accurate Python golden model**, a physical scene simulator and an automated verification & validation suite.
Everything runs on open-source tools (Icarus Verilog, Verilator, Yosys, Python/NumPy/SciPy); **no hardware is needed**.

![range-Doppler map](docs/figures/rd_map.png)

*Range–Doppler map of the reference scene (three small UAV-like movers, a close pair, static clutter, TX–RX leakage and a DC offset),
produced by the same fixed-point arithmetic that the RTL implements bit for bit.*

## Key results

<!-- BEGIN:TABLE_KEY -->
| metric | result |
|---|---|
| RTL vs golden model | bit-exact: FFT, complex multiplier, CFAR core, corner-turn memory, power map and detection list of every simulated frame (incl. full-size 512 x 64 at real-time ADC cadence) |
| 2-D processing gain (Hann x Hann) | 41.63 dB analytic, 41.36 dB measured on the fixed-point chain |
| False-alarm control | measured/design Pfa = 0.99-1.03x with independent cells (validates the theory); Hann windows: 1.3-5.8x too high with i.i.d. design, 0.94-1.06x with the window-aware design |
| Detection sensitivity | Pd = 0.9 at 15.7 dB cell SNR (Pfa 1e-5, CA-CFAR, Hann); theory 15.5 dB with correlated references |
| Estimation accuracy | 1.7 cm range / 3.5 cm/s velocity RMS at 29 dB cell SNR (bin sizes 74.9 cm, 152 cm/s); 2.5x the Cramer-Rao bound |
| Demo scene | SO-CFAR finds all 5 targets in 100 % of 100 noise realisations (close pair, 2.2 m apart, resolved in 100 %); CA-CFAR 60 % (pair resolved in 0 %, target masking); static clutter suppressed by 55 dB |
| Latency / load @ 100 MHz | 741 us from the last ADC sample to the detection list; 18 % of the 4.096 ms frame period |
| Synthesis estimate (Yosys, 7-series, generic) | 5,296 LUT, 3,342 FF, 64 DSP48E1, 48 RAMB36 + 2 RAMB18 |
| Static checks | Verilator -Wall and Icarus -Wall: 0 warnings (top level and every module) |
<!-- END:TABLE_KEY -->

The tables and headline numbers of this README are generated from `results/*.json` by `scripts/summarize_results.py`; every experiment is
reproducible with one command (see [Reproducing the results](#6-getting-started)).

---

## Contents

1. [System specification](#1-system-specification)
2. [Architecture](#2-architecture)
3. [Engineering theory](#3-engineering-theory)
4. [Verification and validation](#4-verification-and-validation)
5. [Repository layout](#5-repository-layout)
6. [Getting started](#6-getting-started)
7. [Using and porting the design](#7-using-and-porting-the-design)
8. [Limitations and roadmap](#8-limitations-and-roadmap)
9. [License](#9-license)

---

## 1. System specification

### 1.1 Waveform and derived performance

| Parameter | Value | Relation |
|---|---|---|
| Centre frequency $f_c$ | 24.125 GHz ($\lambda$ = 12.43 mm) | |
| Swept bandwidth $B$ | 200 MHz (24.025 – 24.225 GHz) | |
| Chirp (sampled ramp) $T_c$ / repetition interval $T_\mathrm{pri}$ | 51.2 µs / 64 µs | |
| Slope $S$ | 3.906 THz/s | $S = B/T_c$ |
| ADC | 12 bit I/Q (complex), $f_s$ = 10 MS/s | $N/f_s = T_c$ |
| Samples per chirp $N$ / chirps per frame $N_D$ | 512 / 64 | range-FFT / Doppler-FFT size |
| Frame (CPI) / frame rate | 4.096 ms / 244.1 Hz | $N_D T_\mathrm{pri}$ |
| Range resolution = bin spacing $\Delta R$ | 0.749 m | $c/2B$ |
| Usable range bins / maximum range | 256 / 191.9 m | $N/2$ positive beat frequencies |
| Velocity resolution $\Delta v$ | 1.517 m/s | $\lambda / (2 N_D T_\mathrm{pri})$ |
| Unambiguous velocity | ±48.5 m/s | $\lambda / (4 T_\mathrm{pri})$ |
| 2-D coherent processing gain (Hann × Hann) | 41.63 dB | see [§3.3](#33-windowing-and-processing-gain) |
| Target clock | 100 MHz | ADC cadence = 1 sample / 10 clocks |

Every waveform / datapath parameter is a field of `fmcwrdp.config.RadarConfig` **and** a parameter of the RTL
(table in [§7](#7-using-and-porting-the-design)); transform sizes, word lengths, windows and CFAR geometry are configurable.

### 1.2 Processing chain and numeric formats

| Stage | Operation | Word format (signed unless noted) |
|---|---|---|
| ADC → internal | `x << 2` (2 extra fractional bits keep arithmetic noise far below the ADC noise) | 12 b → 14 b |
| Range window | Hann, table Q1.15 (unsigned, 1.0 = 32768), round-half-up | 14 b → 14 b |
| Range FFT | 512-point radix-2 DIF **SDF**, no scaling (full bit growth), twiddles Q2.14, round-half-up per multiplication | 14 b in → 16 … 24 b (stage outputs) |
| Corner-turn write | keep bins 0…255, `(x + 32) >> 6`, saturate | 24 b → 16 b (I and Q) |
| Static-clutter removal (optional) | subtract per-bin mean over 64 chirps, round-half-up mean, saturate | 16 b |
| Doppler window | Hann (64), Q1.15 | 16 b |
| Doppler FFT | 64-point SDF, full bit growth | 16 b in → 23 b out |
| Power | $\lvert X\rvert^2 = \mathrm{re}^2 + \mathrm{im}^2$, fft-shifted Doppler index, saturating | 46 b → 32 b unsigned |
| CFAR | sliding window sums, $T=(\text{ref sum} \cdot \alpha) \gg 16$, $\alpha$ in Q8.16 | sums 37 b, product 61 b, threshold 45 b |

### 1.3 Top-level interface (`rtl/fmcw_rdp_top.v`)

| Signal | Dir | Description |
|---|---|---|
| `clk`, `rst_n` | in | clock, synchronous active-low reset |
| `s_valid`, `s_i`, `s_q` | in | ADC I/Q sample (12 b two's complement); any idle gaps allowed, **no back-pressure** |
| `s_sof` | in | high with the first sample of the first chirp of a frame (frame alignment marker, chirp boundary only) |
| `cfg_clutter_en` | in | static-clutter (mean) removal on / off |
| `cfg_cfar_mode[1:0]` | in | 0 = CA, 1 = GO, 2 = SO |
| `cfg_alpha_full`, `cfg_alpha_edge` | in | threshold factors (Q8.16): both half-windows available / single-sided window at the profile edges |
| `cfg_min_pwr` | in | absolute power floor for a detection |
| `det_valid`, `det_d`, `det_r`, `det_pwr`, `det_thr` | out | one record per CFAR-exceeding cell: fft-shifted Doppler bin, range bin, cell power, threshold |
| `frame_done` | out | pulse when the CFAR scan of a frame has finished |
| `status[5:0]` | out | sticky flags: `[0]` range-FFT saturation, `[1]` power saturation, `[2]` range-stage overrun, `[3]` Doppler-FFT overrun, `[4]` Doppler-stage overrun (new frame while busy), `[5]` CFAR overrun |

**Timing contract.** Each chirp delivers exactly 512 samples. After the last sample of a chirp the range FFT needs
$N-1$ flush beats plus ≈ 36 cycles of pipeline latency (≈ 550 clocks in total, 5.5 µs at 100 MHz); the next chirp must not start earlier
(the reference schedule leaves 1290 clocks = 12.9 µs). A violation is *detected* (`status[2]`), never silent.
The Doppler stage (≈ 566 µs) and CFAR scan (≈ 170 µs) of frame *n* complete long before frame *n + 1* has finished arriving
(4.096 ms); the corner-turn memory is double-buffered (ping-pong), the power map is single-buffered.
Detections are emitted in raster order (Doppler bin ascending, then range bin ascending); velocity of bin $d$ is $(d - N_D/2)\,\Delta v$ (positive = receding).

---

## 2. Architecture

```mermaid
flowchart LR
    ADC["ADC I/Q<br/>12 bit, 10 MS/s"] --> WR["range window<br/>Hann Q1.15"]
    WR --> RF["512-pt SDF FFT<br/>full bit growth"]
    RF --> RQ["bins 0..255<br/>round, saturate to 16 b"]
    RQ --> CT[("corner-turn RAM<br/>2 banks x 256 x 64 x 32 b")]
    CT --> MR["mean removal<br/>static clutter"]
    MR --> WD["Doppler window<br/>Hann Q1.15"]
    WD --> DF["64-pt SDF FFT<br/>full bit growth"]
    DF --> PW["power, fft-shift<br/>saturate to 32 b"]
    PW --> RD[("range-Doppler<br/>power map<br/>64 x 256 x 32 b")]
    RD --> CF["CA / GO / SO<br/>CFAR scan along range"]
    CF --> DET["detections<br/>d, r, power, threshold"]
```

| Module | Function |
|---|---|
| `range_proc` | sample/chirp counters, ADC → window → 512-pt FFT (burst mode) → requantise → corner-turn RAM; raises `frame_ready` |
| `doppler_proc` | per range bin: optional mean pass, window, 64-pt FFT, power, fft-shift, power-map write |
| `cfar_engine` + `cfar_ca_1d` | row-by-row scan of the power map; streaming CA / GO / SO detector |
| `fft_sdf` (`fft_sdf_stage`, `sdf_delay`, `cmul_rnd`, `fft_twiddle_rom`) | streaming radix-2 DIF FFT, 1 sample/clock |
| `fft_sdf_blk` | burst wrapper: accepts $N$ samples, injects $N-1$ zero beats, drains, clears |
| `win_mult`, `dpram` | window ROM + multiplier; block-RAM inference |

**Single-path-delay-feedback FFT.** Stage $s$ of an $N = 2^L$ point FFT has a feedback delay line of $D = N/2^{s+1}$ words.
For every $2D$ valid input beats it first *fills* the delay line with the first half-block while emitting the (twiddle-rotated)
differences of the previous block, then *computes* $a+b$ (emitted) and $a-b$ (fed back). Counters advance only on valid input,
so arbitrary idle cycles are tolerated, and the stage emits nothing until its first block has been absorbed. The last stage
(twiddle = 1) has no multiplier; every other stage uses one `cmul_rnd` (4 real multipliers, 3-cycle latency) and a twiddle ROM indexed
by $r \ll s$. Output is in bit-reversed order; the range stage writes it straight into the corner-turn memory at the bit-reversed
address (only even output positions — bins $k < N/2$ — are kept), and the Doppler stage un-reverses while flipping the MSB (fft-shift).

**Corner turn.** Word = `{re, im}` (2 × 16 b), address `{bank, range bin k, chirp m}`: the Doppler stage reads one range bin's 64
chirps from consecutive addresses; `bank` toggles every frame.

**CFAR core.** For a row of $M = 256$ power words plus $P = G + T$ zero pad beats the core keeps a delay line and two incrementally updated window
sums ($\text{sum} \mathrel{+}= \text{new} - \text{old}$, so cost is independent of $T$), selects the reference (sum / max / min of the two half-windows),
multiplies by $\alpha$ and compares — 4 pipeline stages, 1 cell per clock. Cells lacking a complete half-window use the single-sided
window and `cfg_alpha_edge` (a different $\alpha$ keeps Pfa constant at the profile edges).

**Frame timeline** (real-time cadence: one ADC sample per 10 clocks, chirp period 6400 clocks, 100 MHz; two consecutive frames, RTL simulation):

<!-- BEGIN:TABLE_RTL -->
| stage (100 MHz clock) | clock cycles | time |
|---|---:|---:|
| last ADC sample -> `frame_ready` (range FFT flush + corner-turn write) | 539 | 5.4 us |
| Doppler stage, all 256 range bins | 56577 | 565.8 us |
| CFAR scan of the 64 x 256 map | 17030 | 170.3 us |
| **last ADC sample -> `frame_done`** | **74146** | **741.5 us** |

Frame period 4096 us -> processing duty cycle **18.1 %**; Doppler stage 221 cycles per range bin, CFAR 1.04 cycles per map cell; 892,128 clock cycles simulated, status register = 0, all frames bit-exact: **True**.
<!-- END:TABLE_RTL -->

---

## 3. Engineering theory

### 3.1 FMCW signal model

A chirp $s_\mathrm{tx}(t)=\exp\{j2\pi(f_0 t+\tfrac{S}{2}t^2)\}$ reflected by a target at range $R$ returns after $\tau = 2R/c$.
Mixing echo and transmit signal (I/Q de-chirp) leaves the beat signal

$$
s_b(t)\approx A\,\exp\{\,j2\pi\,(f_0\tau + S\tau\,t - \tfrac{S}{2}\tau^2)\,\},\qquad f_b = S\tau = \frac{2SR}{c},
$$

so the range FFT bin spacing $f_s/N = 1/T_c$ corresponds to $\Delta R = c/2B$. For a target with radial velocity $v$ (positive = receding) the delay
changes from chirp to chirp, $\tau_m = 2(R_0 + v\,m\,T_\mathrm{pri})/c$, which adds a slow-time phase ramp $2\pi f_d\,m\,T_\mathrm{pri}$ with
$f_d = 2v/\lambda$; the Doppler FFT over $N_D$ chirps resolves $\Delta v = \lambda/(2N_DT_\mathrm{pri})$ with ambiguity at $\pm\lambda/(4T_\mathrm{pri})$.

### 3.2 Range–Doppler coupling and reference point

The beat frequency also contains $f_d$, so a moving target appears displaced by $R_\mathrm{meas} = R + v f_c/S$ (0.25 m at 40 m/s).
After the velocity is known, `detect.to_physical` removes it: $\hat R = R_\mathrm{meas} - \hat v f_c/S$. The estimate refers to the **centre of the
coherent interval** ($R_0 + v N_D T_\mathrm{pri}/2$, up to 8 cm from the first-chirp range at 40 m/s); all accuracy figures use that reference.

### 3.3 Windowing and processing gain

Coherent gain per axis for window $w$: $G = (\sum w_n)^2 / \sum w_n^2$. For Hann it is 25.33 dB ($N=512$) and 16.30 dB ($N_D=64$),
total **41.63 dB** between per-sample input SNR and range-Doppler cell SNR (bin-centred target). Hann costs 1.76 dB per axis against the
rectangular window but lowers side lobes to −31 dB (decaying 18 dB/octave); a bin-centred tone leaks only into the two adjacent bins.
The measured gain on the fixed-point chain is 0.27 dB lower (see [§4.5](#45-detection-probability-and-processing-gain)): the 16-bit corner-turn word has to resolve a noise floor of only ≈ 3.5 LSB.

### 3.4 Fixed-point design: bit growth instead of scaling

No scaling is applied inside an FFT, so there is no per-stage gain error and no block-floating-point bookkeeping. Because $|a \pm b| \le |a| + |b|$
and twiddles have unit modulus, after $L$ stages the *modulus* of any sample is at most $2^L\sqrt{2}\,2^{W-1}$ for $W$-bit inputs, hence
**$W + L + 1$ bits per component are always sufficient** — overflow is impossible, no saturation logic is needed inside the FFT (it is
checked in `tests/test_fxp.py` against worst-case inputs). Stage $s$ output is $W + 2 + s$ bits (the rotated difference can reach $\sqrt2$ times the
component range). The only requantisation points are the corner-turn word (round + saturate, `rng_shift`) and the power word (saturate).
Rounding is *round-half-up* everywhere, i.e. `(x + 2^(s-1)) >>> s`, which is what the RTL implements, so model and RTL agree bit for bit.

Twiddles use Q2.14 so that $+1.0$ is exactly representable; $W^0 = 1$ and $W^{N/4} = -j$ are exact, which makes the sum path (rotated by $W^0$) pass through the
multiplier unchanged and lets all paths share one latency.

### 3.5 CFAR detection

With a square-law detector and thermal noise, cell power is exponentially distributed. The CFAR threshold is $T = \beta \cdot Z$ where $Z$ is the
reference statistic of the training cells (this design applies $\beta$ to the *sum*, $\alpha = N_\mathrm{ref}\beta$ in the classic mean notation).
For $n$ training cells per side and i.i.d. reference cells:

$$
P_\mathrm{fa}^\mathrm{CA} = (1+\beta)^{-2n},\qquad
P_\mathrm{fa}^\mathrm{SO/GO} = \mathbb{E}\!\left[e^{-\beta\,\min/\max(L,R)}\right],\quad L,R\sim\mathrm{Gamma}(n,1),
$$

solved numerically for $\beta$ (`cfar_theory.solve_beta`). **CA** (sum of both sides) is the baseline; **GO** (larger half) suppresses false alarms at clutter edges;
**SO** (smaller half) avoids *target masking*: with CA a second target inside the training window inflates the threshold of both
(see [§4.7](#47-reference-scene)). **Edge cells** use the single-sided window with $\beta_\mathrm{edge} = P_\mathrm{fa}^{-1/n} - 1$, so Pfa stays constant over the whole profile.

**Window-induced correlation.** A tapered range window correlates adjacent range bins (Hann: $r_1 = -2/3$, $r_2 = 1/6$, zero beyond), so the reference cells are not
independent although the cell under test is (guard cells $G = 2$ ≥ correlation length). The reference sum is then $S=\sum_j \lambda_j E_j$ with $E_j \sim \mathrm{Exp}(1)$ and $\lambda_j$ the
eigenvalues of the window's covariance matrix, which gives the *exact* CA result

$$
P_\mathrm{fa}^\mathrm{CA} = \prod_{j=1}^{n}(1+\beta\lambda_j)^{-2}.
$$

For Hann this means the i.i.d. design yields several times too many false alarms (CA: ×2.2 / ×3.5 / ×5.8 at design Pfa of 1e-3 / 1e-4 / 1e-5, measured in §4.4). The threshold
factors are therefore calibrated on noise-only frames of the *actual fixed-point chain* (`calibrate.py`; empirical quantile of $p_\mathrm{CUT}/\text{ref}$, which also absorbs
quantisation noise); for CA the closed form above agrees with the Monte-Carlo value to ≈ 1 % in $\beta$. The $\alpha$ registers are software-programmed, so the RTL is unchanged.

### 3.6 Static-clutter removal

Subtracting the per-range-bin mean over the 64 chirps removes everything at zero Doppler (ground clutter, poles, TX–RX leakage, ADC DC offset) at the cost of a **blind notch**:
the zero-Doppler row is empty and targets with $|v| \lesssim \Delta v \approx 1.5$ m/s are suppressed (Hann: the two adjacent rows are partially attenuated).
Disable `cfg_clutter_en` to see stationary returns.

---

## 4. Verification and validation

### 4.1 Strategy

| Level | What is checked | How | Evidence |
|---|---|---|---|
| Arithmetic | rounding / saturation / bit-reversal / twiddles / windows / growth bound | `tests/test_fxp.py` | 16 tests |
| Algorithm | FFT vs exact FFT (SQNR), CFAR vs brute-force definition, CFAR theory vs Monte Carlo, window correlation theory, physics (sign convention, coupling, localisation, clutter, masking), CLI tooling | `tests/test_golden_chain.py`, `tests/test_scripts.py` | 25 tests |
| RTL unit | `cmul_rnd` (incl. saturation), SDF FFT (sizes 8 … 512, random gaps, worst-case / impulse / tone stimuli, one-sample-per-clock streaming), CFAR core (CA/GO/SO, $T$ = 1 … 16, $G$ = 0 … 3, all-max / all-zero rows, random gaps, `min_pwr`) | Icarus Verilog test-benches, **bit-exact** comparison with the model | 32 tests |
| RTL frame | corner-turn memory, complete power map and detection list of every frame; mini configuration (64 × 16) in 6 variants (CA/GO/SO, clutter on/off, real-time cadence), full size (512 × 64) two frames back-to-back, protocol-violation flag | `tb_top`, RAM dumps vs `golden.process_frame` | 8 tests |
| System | Pfa, Pd, processing gain, estimation accuracy, precision budget | Monte Carlo on the bit-accurate chain vs closed-form theory / CRLB | §4.3 – §4.6 |
| Static | lint, synthesis | Verilator `-Wall`, Icarus `-Wall`, Yosys | §4.9, §4.10 |

**81 regression tests, all passing** (`make test`, ≈ 40 s). The test-benches also count `x` values on every FFT output; memory dumps that contain `x` fail to parse and therefore fail the comparison.

### 4.2 RTL ≡ model

A single *golden model* (`fmcwrdp/golden.py`, built on `fmcwrdp/fxp.py`) defines every rounding, truncation, saturation and ordering convention; the RTL reproduces it exactly.
At real-time cadence (see the timeline in §2) both frames match bit for bit in the corner-turn banks, the 64 × 256 power map and the detection list.

### 4.3 Fixed-point precision

Bit-exact FFT versus the exact (double-precision) FFT of the same windowed data, ADC-noise input ($\sigma = 4$ LSB) and a full-scale tone (`scripts/validate_fft_precision.py`):

<!-- BEGIN:TABLE_PRECISION -->
| extra fractional bits | SQNR, ADC-noise input [dB] | SNR loss of the noise floor [dB] | tone SQNR, 12-bit twiddles [dB] | tone SQNR, 16-bit twiddles [dB] | tone SQNR, 18-bit twiddles [dB] |
|---|---|---|---|---|---|
| 0 | 17.9 | 0.0700 | 62.7 | 66.8 | 66.8 |
| 1 | 23.7 | 0.0186 | 63.8 | 72.4 | 72.5 |
| 2 | 29.6 | 0.0048 | 64.2 | 78.1 | 78.6 |
| 3 | 35.4 | 0.0012 | 64.2 | 82.8 | 84.0 |

| rng_shift | processing-gain loss [dB] | full-scale-tone headroom [dB] | noise sigma in corner-turn word [LSB] |
|---|---|---|---|
| 4 | -0.08 | -12.0 | 13.9 |
| 5 | -0.13 | -6.0 | 7.0 |
| 6 | -0.24 | +0.0 | 3.6 |
| 7 | -0.68 | +6.0 | 1.9 |
| 8 | -1.61 | +12.0 | 1.0 |
<!-- END:TABLE_PRECISION -->

Each extra fractional bit buys ≈ 6 dB; two bits make the FFT's own noise 0.005 dB, i.e. irrelevant against the ADC noise. 16-bit twiddles are at the knee
(18 bits gain only 0.5 dB of tone SQNR). The corner-turn word is the real compromise: `rng_shift = 6` just fits a full-scale tone in 16 bits (0 dB headroom) and costs 0.25 dB of
processing gain; one bit less shift gives back 0.1 dB but saturates tones above −6 dBFS.

![FFT precision](docs/figures/fft_precision.png)

### 4.4 False-alarm control

Noise-only frames through the complete fixed-point chain (700 frames, rows adjacent to the clutter notch excluded, interior cells; thousands of false alarms per point):

<!-- BEGIN:TABLE_PFA -->
**Hann windows** (measured Pfa, ratio to design):

| design Pfa | CA, i.i.d. design | CA, window-aware | GO, i.i.d. design | GO, window-aware | SO, i.i.d. design | SO, window-aware |
|---|---|---|---|---|---|---|
| 1e-04 | 3.21e-04 (**3.21x**) | 1.02e-04 (**1.02x**) | 2.78e-04 (**2.78x**) | 9.37e-05 (**0.94x**) | 5.78e-04 (**5.78x**) | 1.06e-04 (**1.06x**) |
| 1e-03 | 2.08e-03 (**2.08x**) | 9.99e-04 (**1.00x**) | 1.84e-03 (**1.84x**) | 1.02e-03 (**1.02x**) | 3.40e-03 (**3.40x**) | 9.86e-04 (**0.99x**) |
| 1e-02 | 1.45e-02 (**1.45x**) | 1.00e-02 (**1.00x**) | 1.30e-02 (**1.30x**) | 9.97e-03 (**1.00x**) | 2.06e-02 (**2.06x**) | 1.01e-02 (**1.01x**) |

Closed-form prediction for the i.i.d.-designed CA threshold under Hann windows (eigenvalue formula of the theory section): 2.2x at 1e-03, 3.5x at 1e-04, 5.8x at 1e-05.

**Rectangular windows** (independent reference cells; i.i.d. theory is exact):

| design Pfa | CA | GO | SO |
|---|---|---|---|
| 1e-04 | 1.03e-04 (**1.03x**, 1037 FA) | 1.00e-04 (**1.00x**, 1012 FA) | 1.03e-04 (**1.03x**, 1033 FA) |
| 1e-03 | 9.89e-04 (**0.99x**, 9964 FA) | 9.92e-04 (**0.99x**, 10000 FA) | 9.93e-04 (**0.99x**, 10010 FA) |
| 1e-02 | 9.92e-03 (**0.99x**, 99949 FA) | 9.91e-03 (**0.99x**, 99871 FA) | 9.96e-03 (**1.00x**, 100407 FA) |
<!-- END:TABLE_PFA -->

With independent reference cells (rectangular windows) the measured Pfa equals the design for CA, GO and SO — this validates the theory, the fixed-point chain and the CFAR RTL's thresholds end to end.
With Hann windows the i.i.d. design is up to 5.8× off; the window-aware design restores design Pfa to within ±6 %.

![Pfa validation](docs/figures/cfar_pfa.png)

### 4.5 Detection probability and processing gain

Twelve bin-centred, non-fluctuating targets per frame at random range bins, 1800 trials per SNR point, CA-CFAR with window-aware threshold at design Pfa = 1e-5:

<!-- BEGIN:TABLE_PD -->
| cell SNR [dB] | measured Pd | 95 % CI | theory, Hann-correlated | theory, i.i.d. (ideal) |
|---|---|---|---|---|
| 9 | 0.038 | 0.029 - 0.048 | 0.050 | 0.088 |
| 10 | 0.074 | 0.063 - 0.088 | 0.097 | 0.168 |
| 11 | 0.153 | 0.136 - 0.170 | 0.177 | 0.301 |
| 12 | 0.271 | 0.250 - 0.292 | 0.306 | 0.488 |
| 13 | 0.453 | 0.430 - 0.476 | 0.482 | 0.699 |
| 14 | 0.651 | 0.628 - 0.673 | 0.679 | 0.872 |
| 15 | 0.801 | 0.782 - 0.819 | 0.850 | 0.966 |
| 16 | 0.936 | 0.923 - 0.946 | 0.951 | 0.995 |
| 17 | 0.988 | 0.982 - 0.993 | 0.990 | 1.000 |
| 18 | 0.995 | 0.991 - 0.998 | 0.999 | 1.000 |
| 19 | 1.000 | 0.998 - 1.000 | 1.000 | 1.000 |
| 20 | 1.000 | 0.998 - 1.000 | 1.000 | 1.000 |

SNR required for Pd = 0.9: **15.74 dB measured**, 15.50 dB Hann-correlated theory, 14.30 dB ideal i.i.d. theory (Pd = 0.5: 13.24 / 13.09 / 12.06 dB).
<!-- END:TABLE_PD -->

Two effects separate measurement and ideal theory: the **window-correlated reference cells** (Hann; 1.2 dB, included in the red curve) and the **fixed-point processing-gain loss**
(the measured curve sits ≈ 0.25 dB to the right of it). **2-D processing gain** (bin-centred target, Hann × Hann): <!-- BEGIN:TABLE_GAIN -->
analytic **41.63 dB**, measured on the bit-accurate chain **41.36 dB** (-0.27 dB).
<!-- END:TABLE_GAIN -->

![Pd vs SNR](docs/figures/cfar_pd.png)

### 4.6 Estimation accuracy

Random off-grid targets (20 – 170 m, 4 – 40 m/s, random phase, physical FMCW model), CA-CFAR detection, exact Hann amplitude-ratio interpolation and range–Doppler-coupling compensation,
900 targets per SNR point:

<!-- BEGIN:TABLE_ACCURACY -->
| cell SNR [dB] | Pd | range RMS [cm] | CRLB [cm] | ratio | velocity RMS [cm/s] | CRLB [cm/s] | ratio |
|---|---|---|---|---|---|---|---|
| 14 | 0.502 | 9.8 | 3.9 | 2.5x | 19.2 | 7.9 | 2.4x |
| 17 | 0.951 | 6.8 | 2.8 | 2.5x | 14.6 | 5.6 | 2.6x |
| 20 | 1.000 | 5.2 | 1.9 | 2.7x | 10.7 | 3.9 | 2.7x |
| 23 | 1.000 | 3.5 | 1.4 | 2.5x | 7.3 | 2.8 | 2.6x |
| 26 | 1.000 | 2.4 | 1.0 | 2.4x | 5.1 | 2.0 | 2.6x |
| 29 | 1.000 | 1.7 | 0.7 | 2.5x | 3.5 | 1.4 | 2.5x |
<!-- END:TABLE_ACCURACY -->

The error follows the Cramér–Rao bound at a constant factor of ≈ 2.5 (the Hann window's noise bandwidth plus 3-point interpolation), with no bias floor; range / velocity bins are 74.9 cm / 152 cm/s.

![estimation accuracy](docs/figures/estimation_accuracy.png)

### 4.7 Reference scene

Three small movers (UAV-A/B/C), a closely spaced pair (2.2 m apart, same velocity), four static reflectors including a TX–RX leakage line at 1.5 m (+20 dB per-sample SNR) and a DC offset (30, −20) LSB;
per-sample input SNR between −18 and −13 dB (cell SNR 23.6 – 28.6 dB), noise σ = 4 LSB. Thresholds are window-aware at Pfa = 1e-5.

<!-- BEGIN:TABLE_DEMO -->
| target | truth: range (CPI centre) / velocity | cell SNR [dB] | CA-CFAR estimate (error) | SO-CFAR estimate (error) |
|---|---|---|---|---|
| UAV-A | 62.31 m / +7.40 m/s | 23.6 | R 62.32 m (+0.01), v 7.50 m/s (+0.10) | R 62.32 m (+0.01), v 7.50 m/s (+0.10) |
| UAV-B | 121.08 m / -11.60 m/s | 24.6 | R 121.07 m (-0.01), v -11.59 m/s (+0.01) | R 121.07 m (-0.01), v -11.59 m/s (+0.01) |
| UAV-C | 151.54 m / +18.20 m/s | 28.6 | R 151.55 m (+0.01), v 18.11 m/s (-0.09) | R 151.55 m (+0.01), v 18.11 m/s (-0.09) |
| pair-1 | 88.01 m / +3.00 m/s | 25.6 | **missed** | R 87.96 m (-0.04), v 3.00 m/s (-0.01) |
| pair-2 | 90.21 m / +3.00 m/s | 25.6 | **missed** | R 90.24 m (+0.04), v 3.13 m/s (+0.13) |

CA-CFAR: 17 cells above threshold, 3 peaks, 0 false peaks - SO-CFAR: 25 cells, 6 peaks, 1 false peak(s). Static clutter: strongest zero-Doppler return 63.0 dB above the noise floor without removal, 7.7 dB with removal (53 -> 17 CFAR cells).
<!-- END:TABLE_DEMO -->

* **Masking.** Each member of the pair lies ≈ 3 bins from the other, i.e. inside its CA training cells, which lifts the CA threshold above both peaks (red curve below). SO-CFAR thresholds against the quieter half-window and finds both (statistics over independent realisations below).
* **False peaks.** An unmatched peak (SO panel of the map at the top, 136 m / −17.7 m/s) is an ordinary noise exceedance (0.1 dB over its threshold); the Monte-Carlo rate below is the expected false-peak rate at Pfa = 1e-5.
* **Clutter.** Static returns reach > 60 dB above the noise floor and vanish with mean removal.

<!-- BEGIN:TABLE_DEMO_STATS -->
100 independent noise / phase realisations per CFAR mode (window-aware thresholds, Pfa = 1e-5):

| CFAR | detection rate, all 5 targets | pair resolved in | false peaks per frame |
|---|---|---|---|
| CA | 60 % | 0 % | 0.110 |
| GO | 60 % | 0 % | 0.110 |
| SO | 100 % | 100 % | 0.110 |
<!-- END:TABLE_DEMO_STATS -->

![masking](docs/figures/cfar_masking.png)

![clutter removal](docs/figures/clutter_removal.png)

### 4.8 Latency and throughput

See the frame timeline in [§2](#2-architecture). The range FFT sustains one sample per clock (verified: contiguous valid output for 6 back-to-back blocks, `tests/test_rtl_units.py`), the Doppler stage needs
221 clocks per range bin (three passes of 64 beats — mean, FFT feed, flush — plus ≈ 29 clocks of pipeline latency; a continuous-feed variant would roughly halve it), the CFAR scan one clock per map cell plus $G + T$ pad beats per row.

### 4.9 Synthesis estimate

Yosys 0.33 `synth_xilinx -family xc7 -flatten` (generic 7-series mapping, **synthesis only — no place & route, no timing closure**; the 100 MHz clock is the design target, not a measured Fmax):

<!-- BEGIN:TABLE_SYNTH -->
| Block | LUT | FF | DSP48E1 | RAMB36 | RAMB18 | LUTRAM (RAM32M/RAM64M) | CARRY4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| whole design (fmcw_rdp_top) | 5296 | 3342 | 64 | 48 | 2 | 72/12 | 790 |
| range stage (window + 512-pt FFT) | 2971 | 1293 | 34 | 0 | 2 | 37/12 | 414 |
| Doppler stage (mean, window, 64-pt FFT, power) | 1838 | 977 | 26 | 0 | 0 | 35/0 | 304 |
| CFAR scan engine | 507 | 1072 | 4 | 0 | 0 | 0/0 | 72 |
<!-- END:TABLE_SYNTH -->

The 48 RAMB36 are the corner-turn memory (32 K × 32 b → 32 tiles) and the power map (16 K × 32 b → 16 tiles); the 64 DSP48E1 are 32 + 20 for the two FFTs' complex multipliers
(8 + 5 stages × 4), 4 for the window multipliers, 4 for the squarer and 4 for the CFAR threshold product.

### 4.10 Static checks

`make lint` runs Verilator 5.020 `-Wall` on the top level and on every module as its own top (default parameters) and Icarus `-Wall`: zero warnings. The only waivers are three
`lint_off UNUSEDSIGNAL` pragmas on intentionally discarded sign-copy bits.

---

## 5. Repository layout

<!-- BEGIN:TREE -->
```text
fmcw-radar-rtl/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- docs/
|   `-- figures/   # figures embedded below
|-- fmcwrdp/
|   |-- __init__.py
|   |-- calibrate.py   # Monte-Carlo (window-aware) threshold calibration
|   |-- cfar_theory.py   # CFAR design and detection theory
|   |-- config.py   # RadarConfig: waveform, word lengths, CFAR parameters
|   |-- detect.py   # peak extraction, interpolation, physical units
|   |-- fxp.py   # bit-exact fixed-point primitives and R2SDF FFT model
|   |-- golden.py   # bit-exact model of the complete chain
|   |-- roms.py   # ROM image generation
|   |-- rtl.py   # Icarus Verilog build/run helpers
|   |-- rtl_tests.py   # RTL-vs-model comparison flows
|   `-- scene.py   # FMCW beat-signal / target / clutter / ADC simulator
|-- results/   # verified outputs (JSON / Markdown)
|-- rom/   # twiddle / window ROM images ($readmemh)
|-- rtl/
|   |-- cfar_ca_1d.v   # streaming CA / GO / SO-CFAR core (sliding sums)
|   |-- cfar_engine.v   # power-map scanner + detection output
|   |-- cmul_rnd.v   # pipelined complex multiplier, round-half-up + saturation (3 cycles)
|   |-- doppler_proc.v   # mean removal, window, Doppler FFT, power, power-map writes
|   |-- dpram.v   # simple dual-port RAM (block-RAM inference)
|   |-- fft_sdf.v   # streaming N-point FFT, full bit growth, 1 sample/clock
|   |-- fft_sdf_blk.v   # burst-mode wrapper (auto flush, drain, clear)
|   |-- fft_sdf_stage.v   # one radix-2 DIF single-path-delay-feedback stage
|   |-- fft_twiddle_rom.v   # twiddle ROM ($readmemh), synchronous read
|   |-- fmcw_rdp_top.v   # top level
|   |-- range_proc.v   # ADC -> window -> range FFT -> corner-turn RAM writes
|   |-- sdf_delay.v   # feedback delay line of the SDF FFT
|   `-- win_mult.v   # window ROM + multiplier
|-- scripts/
|   |-- demo_scene.py   # reference scene, figures, detection table
|   |-- gen_roms.py   # generate ROM images
|   |-- reproduce_all.sh   # regenerate everything
|   |-- rtl_report.py   # real-time-cadence RTL run + latency accounting
|   |-- summarize_results.py   # results -> Markdown tables (this README's numbers)
|   |-- synth_report.py   # Yosys 7-series synthesis report
|   |-- validate_accuracy.py   # estimation accuracy vs CRLB
|   |-- validate_cfar.py   # Pfa / Pd / processing-gain validation
|   `-- validate_fft_precision.py   # fixed-point arithmetic study
|-- tb/
|   |-- tb_cfar.v   # CFAR-core stress test-bench
|   |-- tb_cmul.v   # complex-multiplier stress test-bench
|   |-- tb_fft_blk.v   # FFT burst-mode test-bench (random gaps)
|   |-- tb_fft_stream.v   # FFT continuous-stream / throughput test-bench
|   `-- tb_top.v   # frame-level test-bench (dumps RAM contents + detections)
|-- tests/
|   |-- conftest.py
|   |-- test_fxp.py
|   |-- test_golden_chain.py
|   |-- test_rtl_top.py
|   |-- test_rtl_units.py
|   `-- test_scripts.py
|-- .gitignore
|-- LICENSE
|-- Makefile
|-- README.md
|-- pyproject.toml
`-- requirements.txt
```
<!-- END:TREE -->

---

## 6. Getting started

Tested with Ubuntu 24.04, Python 3.12, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, Icarus Verilog 12.0, Verilator 5.020 and Yosys 0.33. Ubuntu-based distributions (e.g. Zorin OS) use the same `apt` packages; older tool versions were not tested (lint output in particular can differ between Verilator major versions).

```bash
# tools (Ubuntu / Zorin OS / Debian; macOS: brew install icarus-verilog verilator yosys; Windows: use WSL2)
sudo apt install -y iverilog verilator yosys make python3-venv git

git clone https://github.com/islam-8/fmcw-radar-rtl.git
cd fmcw-radar-rtl
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

make test-fast     # model tests + RTL unit and mini-frame simulations     (~20 s)
make test          # + full-size 512 x 64 two-frame RTL simulation         (~40 s)
make lint          # Verilator / Icarus -Wall on every module
```

Expected: `81 passed`. Simulations must run from the repository root (ROM paths for `$readmemh` are relative); the Makefile and the tests take care of this.

**Reproducing the results** (all figures and JSON files; deterministic, fixed seeds):

```bash
python scripts/demo_scene.py              # reference scene, figures, detection table        (~10 s)
python scripts/validate_cfar.py           # Pfa, Pd, processing gain                          (~1 min)
python scripts/validate_fft_precision.py  # arithmetic budget                                 (~20 s)
python scripts/validate_accuracy.py       # accuracy vs CRLB                                  (~1 min)
python scripts/rtl_report.py              # real-time-cadence RTL run, latency                (~1.5 min)
python scripts/synth_report.py            # Yosys utilisation                                 (~2.5 min)
python scripts/summarize_results.py       # refresh the tables in this README
make results                              # all of the above plus lint and tests              (~10 min)
```

CFAR threshold calibration (≈ 1 min per configuration at Pfa = 1e-5) is cached in `results/cfar_calibration.json`; delete the file to recompute from scratch.

Run a single RTL block by hand (from the repository root):

```bash
python scripts/gen_roms.py                                   # (re)generate rom/*.mem
iverilog -g2012 -Wall -s tb_fft_blk -o build/fft.vvp -Ptb_fft_blk.N_LOG2=6 -Ptb_fft_blk.W_IN=12 \
         -DTW_FILE='"rom/twiddle_n64_w16.mem"' tb/tb_fft_blk.v rtl/cmul_rnd.v rtl/fft_twiddle_rom.v \
         rtl/sdf_delay.v rtl/fft_sdf_stage.v rtl/fft_sdf.v rtl/fft_sdf_blk.v
python -c "from fmcwrdp import rtl_tests as T; print(T.fft_case(6, 12, 4, gaps=1, tag='demo')['ok'])"   # stimulus + comparison
```

---

## 7. Using and porting the design

**Parameters** — `RadarConfig` field ↔ RTL parameter of `fmcw_rdp_top`:

| `RadarConfig` | RTL parameter | Default | Meaning |
|---|---|---|---|
| `n_log2` | `N_LOG2` | 9 | log2 samples per chirp (range FFT) |
| `nd_log2` | `ND_LOG2` | 6 | log2 chirps per frame (Doppler FFT) |
| `adc_bits` | `ADC_W` | 12 | ADC width |
| `frac_bits` | `FRAC_W` | 2 | extra fractional bits in the range FFT |
| `tw_w` | `TW_W` | 16 | twiddle width (Q2.(TW_W−2)) |
| `win_frac` | `WIN_FRAC` | 15 | window coefficient fraction bits |
| `mem_w` | `MEM_W` | 16 | corner-turn word per component |
| `rng_shift` | `RNG_SHIFT` | 6 | range-FFT → corner-turn shift (headroom vs resolution, §4.3) |
| `pw`, `pshift` | `PW`, `PSHIFT` | 32, 0 | power-map width / right shift |
| `cfar_g`, `cfar_t` | `CFAR_G`, `CFAR_T` | 2, 8 | guard / training cells per side ($T \le 16$) |
| `alpha_w`, `alpha_f` | `AW`, `AF` | 24, 16 | threshold-factor word / fraction bits |
| `win_range`, `win_doppler` | ROM files | hann | `rect`, `hann`, `hamming`, `blackmanharris` |
| `clutter_en`, `cfar_mode`, `pfa`, `min_pwr` | `cfg_*` ports | on, CA, 1e-5, 0 | run-time configuration (α is computed in software) |

**Changing a configuration.** Edit the fields, generate the ROMs for the new sizes (`python scripts/gen_roms.py --out rom --n-log2 10 --nd-log2 7`), pass the ROM paths with
`-DRDP_TW_FILE_R=... -DRDP_TW_FILE_D=... -DRDP_WIN_FILE_R=... -DRDP_WIN_FILE_D=...` (or override the top-level parameters) and re-run the test flows
(`fmcwrdp.rtl_tests.top_case` / `compare_top` do all of this for any `RadarConfig`; the 64 × 16 test configuration is an example).
Re-derive `rng_shift` from the expected noise floor (§4.3) and calibrate the CFAR factors: `fmcwrdp.calibrate.calibrated_alphas(cfg)`.

**Integration notes.**
* `cfg_*` are static configuration inputs — drive them from a CSR block; change them only between frames.
* The ADC interface has no back-pressure (real-time); honour the timing contract of §1.3 and monitor `status`.
* Detections are *cells*, not targets. Merge clusters on the host or in a tracker: `fmcwrdp.detect.extract_targets` keeps local maxima, interpolates (exact for Hann), converts to range/velocity and removes the range–Doppler coupling.
* The RAMs are inferred (`dpram`: simple dual port, read-first), the delay lines map to distributed RAM / SRL; on a different FPGA family only the vendor-specific inference style may need review.

---

## 8. Limitations and roadmap

* **Synthesis only.** Utilisation comes from a generic Yosys mapping; there is no place & route, no timing report and no power estimate. The RTL was simulated with Icarus Verilog and linted with Verilator, not run on silicon.
* **Idealised front end.** The scene model has linear chirps, white Gaussian noise, ideal I/Q and point scatterers; phase noise, I/Q imbalance, chirp non-linearity and multipath are not modelled. CFAR factors are calibrated for noise; clutter-dominated backgrounds need OS-CFAR or scene-adaptive handling.
* **Blind notch** around zero Doppler after clutter removal (§3.6); velocities beyond ±48.5 m/s alias.
* **1-D CFAR only** (along range per Doppler bin), no 2-D / OS-CFAR, no on-chip peak clustering, no angle estimation (single RX channel), no tracker.
* **Doppler stage is sequential** (mean pass, FFT pass, flush per range bin); overlapping passes or continuous feeding would halve its 566 µs, and an R2²SDF FFT (trivial −j rotation without a multiplier) would save a DSP stage per FFT — neither is needed at the current 18 % duty cycle.
* **Configuration ports are static**; there is no AXI-Lite register block.

Possible extensions: OS-CFAR, 2-D CFAR with line buffers, a cluster/centroid stage, a CSR/AXI-Stream wrapper, multi-RX beamforming, place-and-route constraints for a target board.

---

## 9. License

MIT — see [LICENSE](LICENSE).
