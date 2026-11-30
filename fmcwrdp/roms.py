"""Generation of the ``$readmemh`` ROM images used by the RTL (twiddles and windows)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fxp

ROM_DIR = Path(__file__).resolve().parent.parent / "rom"

# Sizes shipped (committed) in ``rom/``; sufficient for the default design, the mini
# regression configuration and the FFT unit tests.
DEFAULT_TWIDDLE_LOG2 = (3, 4, 5, 6, 7, 8, 9)
DEFAULT_TW_W = 16
DEFAULT_WINDOWS = (("hann", 4), ("hann", 6), ("hann", 9))   # (name, log2 N)
DEFAULT_WIN_FRAC = 15


def _lines(values, bits: int) -> str:
    digits = (bits + 3) // 4
    mask = (1 << bits) - 1
    return "".join(f"{int(v) & mask:0{digits}x}\n" for v in values)


def twiddle_text(n_log2: int, tw_w: int) -> str:
    """One line per k in [0, N/2): ``{wr, wi}`` two's-complement, each ``tw_w`` bits."""
    wr, wi = fxp.twiddle_table(n_log2, tw_w)
    packed = ((wr & ((1 << tw_w) - 1)) << tw_w) | (wi & ((1 << tw_w) - 1))
    return _lines(packed, 2 * tw_w)


def window_text(name: str, n: int, win_frac: int) -> str:
    """One line per sample: unsigned coefficient, ``win_frac + 1`` bits."""
    return _lines(fxp.window_table(name, n, win_frac), win_frac + 1)


def twiddle_filename(n_log2: int, tw_w: int) -> str:
    return f"twiddle_n{1 << n_log2}_w{tw_w}.mem"


def window_filename(name: str, n_log2: int, win_frac: int) -> str:
    return f"win_{name}_n{1 << n_log2}_q{win_frac}.mem"


def write_twiddle(outdir: Path, n_log2: int, tw_w: int) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / twiddle_filename(n_log2, tw_w)
    p.write_text(twiddle_text(n_log2, tw_w))
    return p


def write_window(outdir: Path, name: str, n_log2: int, win_frac: int = DEFAULT_WIN_FRAC) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / window_filename(name, n_log2, win_frac)
    p.write_text(window_text(name, 1 << n_log2, win_frac))
    return p


def default_set() -> dict:
    """{filename: text} of the committed ROM images."""
    out = {}
    for L in DEFAULT_TWIDDLE_LOG2:
        out[twiddle_filename(L, DEFAULT_TW_W)] = twiddle_text(L, DEFAULT_TW_W)
    for name, L in DEFAULT_WINDOWS:
        out[window_filename(name, L, DEFAULT_WIN_FRAC)] = window_text(name, 1 << L, DEFAULT_WIN_FRAC)
    return out


def write_default(outdir: Path = ROM_DIR) -> list:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for fn, text in default_set().items():
        (outdir / fn).write_text(text)
        written.append(outdir / fn)
    return written


def ensure_for_config(cfg, outdir: Path) -> dict:
    """Make sure the four ROM images a configuration needs exist in ``outdir``; return their paths."""
    outdir = Path(outdir)
    write_twiddle(outdir, cfg.n_log2, cfg.tw_w)
    write_twiddle(outdir, cfg.nd_log2, cfg.tw_w)
    write_window(outdir, cfg.win_range, cfg.n_log2, cfg.win_frac)
    write_window(outdir, cfg.win_doppler, cfg.nd_log2, cfg.win_frac)
    names = cfg.rom_files()
    return {k: outdir / v for k, v in names.items()}
