"""Helpers to compile and run the Verilog test-benches with Icarus Verilog (and exchange vectors)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from . import fxp

ROOT = Path(__file__).resolve().parent.parent
RTL = ROOT / "rtl"
TB = ROOT / "tb"
BUILD = ROOT / "build"

FFT_SOURCES = ["cmul_rnd.v", "fft_twiddle_rom.v", "sdf_delay.v", "fft_sdf_stage.v", "fft_sdf.v", "fft_sdf_blk.v"]
TOP_SOURCES = FFT_SOURCES + ["win_mult.v", "dpram.v", "range_proc.v", "doppler_proc.v",
                             "cfar_ca_1d.v", "cfar_engine.v", "fmcw_rdp_top.v"]
CFAR_SOURCES = ["cfar_ca_1d.v"]
CMUL_SOURCES = ["cmul_rnd.v"]


def have_iverilog() -> bool:
    return shutil.which("iverilog") is not None and shutil.which("vvp") is not None


def compile_sim(top: str, sources: Sequence[str], out: Path, params: Optional[dict] = None,
                defines: Optional[dict] = None, tb_file: Optional[str] = None) -> Path:
    """Compile ``tb/<top>.v`` + RTL sources into a vvp image."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["iverilog", "-g2012", "-Wall", "-s", top, "-o", str(out)]
    for k, v in (params or {}).items():
        cmd.append(f"-P{top}.{k}={v}")
    for k, v in (defines or {}).items():
        cmd.append(f'-D{k}={v}')
    cmd.append(str(TB / (tb_file or f"{top}.v")))
    cmd += [str(RTL / s) for s in sources]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("iverilog failed:\n" + r.stdout + r.stderr)
    return out


def run_sim(vvp: Path, plusargs: Optional[dict] = None, timeout: int = 3600) -> str:
    cmd = ["vvp", "-n", str(vvp)]
    for k, v in (plusargs or {}).items():
        cmd.append(f"+{k}={v}")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("vvp failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout


def tb_lines(stdout: str, prefix: str = "TB_") -> list:
    return [ln for ln in stdout.splitlines() if ln.startswith(prefix)]


def kv(line: str) -> dict:
    """Parse ``TB_X a=1 b=2`` into {'a': 1, 'b': 2} (ints where possible)."""
    out = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


# ------------------------------------------------------------------------------ vector files
def write_hex(path: Path, values: Iterable[int], bits: int) -> None:
    digits = (bits + 3) // 4
    mask = (1 << bits) - 1
    with open(path, "w") as f:
        for v in np.asarray(list(values) if not isinstance(values, np.ndarray) else values).ravel():
            f.write(f"{int(v) & mask:0{digits}x}\n")


def write_complex_hex(path: Path, re: np.ndarray, im: np.ndarray, bits: int) -> None:
    digits = (2 * bits + 3) // 4
    mask = (1 << bits) - 1
    with open(path, "w") as f:
        for a, b in zip(np.asarray(re).ravel(), np.asarray(im).ravel()):
            f.write(f"{(((int(a) & mask) << bits) | (int(b) & mask)):0{digits}x}\n")


def read_hex_signed(path: Path, bits: int) -> np.ndarray:
    vals = [int(x, 16) for x in Path(path).read_text().split()]
    return fxp.to_signed(np.array(vals, dtype=np.int64), bits)


def read_hex_unsigned(path: Path) -> np.ndarray:
    return np.array([int(x, 16) for x in Path(path).read_text().split()], dtype=np.int64)


def read_ints(path: Path, ncols: int) -> np.ndarray:
    txt = Path(path).read_text().split()
    if not txt:
        return np.zeros((0, ncols), dtype=np.int64)
    return np.array(txt, dtype=np.int64).reshape(-1, ncols)
