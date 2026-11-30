"""System configuration: waveform, datapath word lengths and CFAR parameters.

The defaults describe the reference design verified in this repository.  All RTL
parameters (``rtl/fmcw_rdp_top.v``) map one-to-one onto fields of :class:`RadarConfig`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

C0 = 299_792_458.0  # speed of light [m/s]

CFAR_CA, CFAR_GO, CFAR_SO = 0, 1, 2
CFAR_MODE_NAMES = {CFAR_CA: "CA", CFAR_GO: "GO", CFAR_SO: "SO"}


@dataclass(frozen=True)
class RadarConfig:
    # ---- waveform / RF -------------------------------------------------------
    fc: float = 24.125e9        # carrier (centre) frequency [Hz]
    bandwidth: float = 200e6    # swept bandwidth [Hz]
    t_chirp: float = 51.2e-6    # sampled ramp duration [s]
    t_pri: float = 64e-6        # chirp repetition interval [s]
    # ---- transform sizes -----------------------------------------------------
    n_log2: int = 9             # samples per chirp = 2**n_log2  (range FFT size)
    nd_log2: int = 6            # chirps per frame  = 2**nd_log2 (Doppler FFT size)
    # ---- datapath ------------------------------------------------------------
    adc_bits: int = 12          # ADC resolution (signed, per I and per Q)
    frac_bits: int = 2          # extra fractional bits carried through the range FFT
    tw_w: int = 16              # twiddle word length (Q2.(tw_w-2))
    win_frac: int = 15          # window coefficient fractional bits (1.0 == 2**15)
    win_range: str = "hann"
    win_doppler: str = "hann"
    mem_w: int = 16             # corner-turn memory word length per component
    rng_shift: int = 6          # right shift (round, saturate) range-FFT out -> mem_w
    pw: int = 32                # power-map word length (saturating)
    pshift: int = 0             # right shift applied to |X|^2 before storing
    # ---- CFAR ----------------------------------------------------------------
    cfar_g: int = 2             # guard cells per side
    cfar_t: int = 8             # training cells per side
    cfar_mode: int = CFAR_CA    # 0 CA, 1 GO, 2 SO
    pfa: float = 1e-5           # design false-alarm probability per cell
    alpha_w: int = 24           # threshold-factor word length
    alpha_f: int = 16           # threshold-factor fractional bits
    min_pwr: int = 0            # absolute power floor for a detection
    clutter_en: bool = True     # static-clutter (mean) removal across chirps
    # ---- implementation ------------------------------------------------------
    f_clk: float = 100e6        # target clock [Hz] (used for latency reporting only)

    # ---- validation ------------------------------------------------------------
    def __post_init__(self):
        if not (3 <= self.n_log2 <= 14):
            raise ValueError("n_log2 must be in 3..14")
        if not (2 <= self.nd_log2 <= 10):
            raise ValueError("nd_log2 must be in 2..10")
        if self.cfar_t < 1 or self.cfar_t > 16:
            raise ValueError("cfar_t must be in 1..16 (accumulator sizing)")
        if self.cfar_g < 0:
            raise ValueError("cfar_g must be >= 0")
        if self.n_rbins < 2 * (self.cfar_g + self.cfar_t) + 1:
            raise ValueError("range-bin count too small for the CFAR window")
        if self.rng_shift < 0:
            raise ValueError("rng_shift must be >= 0")
        if self.win_range not in ("rect", "hann", "hamming", "blackmanharris") or \
           self.win_doppler not in ("rect", "hann", "hamming", "blackmanharris"):
            raise ValueError("unknown window")
        if not 0.0 < self.pfa < 1.0:
            raise ValueError("pfa must be in (0,1)")

    def with_(self, **kw) -> "RadarConfig":
        return replace(self, **kw)

    # ---- derived waveform quantities ----------------------------------------
    @property
    def n_samples(self) -> int:
        return 1 << self.n_log2

    @property
    def n_chirps(self) -> int:
        return 1 << self.nd_log2

    @property
    def n_rbins(self) -> int:
        """Usable (positive-frequency) range bins."""
        return self.n_samples // 2

    @property
    def fs(self) -> float:
        """Complex ADC sample rate [Hz]."""
        return self.n_samples / self.t_chirp

    @property
    def slope(self) -> float:
        """FMCW chirp slope S = B / Tc [Hz/s]."""
        return self.bandwidth / self.t_chirp

    @property
    def wavelength(self) -> float:
        return C0 / self.fc

    @property
    def range_res(self) -> float:
        """Range bin spacing / resolution  c / (2 B)  [m]."""
        return C0 / (2.0 * self.bandwidth)

    @property
    def max_range(self) -> float:
        return self.n_rbins * self.range_res

    @property
    def cpi(self) -> float:
        return self.n_chirps * self.t_pri

    @property
    def vel_res(self) -> float:
        """Velocity bin spacing  lambda / (2 N_D T_pri)  [m/s]."""
        return self.wavelength / (2.0 * self.cpi)

    @property
    def vel_max(self) -> float:
        """Unambiguous velocity  +/- lambda / (4 T_pri)  [m/s]."""
        return self.wavelength / (4.0 * self.t_pri)

    # ---- derived datapath widths ---------------------------------------------
    @property
    def w_rng_in(self) -> int:
        return self.adc_bits + self.frac_bits

    @property
    def w_rng_out(self) -> int:
        return self.w_rng_in + self.n_log2 + 1

    @property
    def w_dop_out(self) -> int:
        return self.mem_w + self.nd_log2 + 1

    @property
    def cfar_p(self) -> int:
        """Window half-span G + T."""
        return self.cfar_g + self.cfar_t

    @property
    def n_ref_full(self) -> int:
        return 2 * self.cfar_t

    # ---- ROM file names ---------------------------------------------------------
    def twiddle_name(self, n_log2: int) -> str:
        return f"twiddle_n{1 << n_log2}_w{self.tw_w}.mem"

    def window_name(self, which: str) -> str:
        if which == "range":
            return f"win_{self.win_range}_n{self.n_samples}_q{self.win_frac}.mem"
        return f"win_{self.win_doppler}_n{self.n_chirps}_q{self.win_frac}.mem"

    def rom_files(self) -> dict:
        return {
            "tw_range": self.twiddle_name(self.n_log2),
            "tw_doppler": self.twiddle_name(self.nd_log2),
            "win_range": self.window_name("range"),
            "win_doppler": self.window_name("doppler"),
        }

    # ---- performance bookkeeping ------------------------------------------------
    def processing_gain_db(self) -> float:
        """Coherent 2-D processing gain (per-sample input SNR -> RD-cell peak SNR) incl. window losses."""
        from .fxp import window_table

        wr = window_table(self.win_range, self.n_samples, self.win_frac).astype(float)
        wd = window_table(self.win_doppler, self.n_chirps, self.win_frac).astype(float)
        g = (wr.sum() ** 2 / (wr ** 2).sum()) * (wd.sum() ** 2 / (wd ** 2).sum())
        return float(10.0 * np.log10(g))

    def summary(self) -> dict:
        return {
            "carrier_GHz": self.fc / 1e9,
            "bandwidth_MHz": self.bandwidth / 1e6,
            "chirp_us": self.t_chirp * 1e6,
            "pri_us": self.t_pri * 1e6,
            "fs_MSps": self.fs / 1e6,
            "slope_THz_per_s": self.slope / 1e12,
            "samples_per_chirp": self.n_samples,
            "chirps_per_frame": self.n_chirps,
            "range_bins": self.n_rbins,
            "range_res_m": self.range_res,
            "max_range_m": self.max_range,
            "vel_res_mps": self.vel_res,
            "vel_unambiguous_mps": self.vel_max,
            "cpi_ms": self.cpi * 1e3,
            "frame_rate_hz": 1.0 / self.cpi,
            "processing_gain_dB": self.processing_gain_db(),
        }


DEFAULT = RadarConfig()
