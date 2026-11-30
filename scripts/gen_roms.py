#!/usr/bin/env python3
"""Generate the twiddle / window ROM images (``$readmemh`` format) consumed by the RTL.

Examples
--------
    python scripts/gen_roms.py                          # (re)generate the committed default set in rom/
    python scripts/gen_roms.py --out build/rom_x --n-log2 10 --nd-log2 7 --tw-w 18 --window blackmanharris
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fmcwrdp import roms  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=roms.ROM_DIR, help="output directory (default: rom/)")
    ap.add_argument("--n-log2", type=int, help="log2(samples per chirp) of a custom configuration")
    ap.add_argument("--nd-log2", type=int, help="log2(chirps per frame) of a custom configuration")
    ap.add_argument("--tw-w", type=int, default=16, help="twiddle word length")
    ap.add_argument("--window", default="hann", help="rect | hann | hamming | blackmanharris")
    ap.add_argument("--win-frac", type=int, default=15)
    a = ap.parse_args()

    if a.n_log2 is None and a.nd_log2 is None:
        files = roms.write_default(a.out)
    else:
        files = []
        for log2 in sorted({a.n_log2, a.nd_log2} - {None}):
            files.append(roms.write_twiddle(a.out, log2, a.tw_w))
            files.append(roms.write_window(a.out, a.window, log2, a.win_frac))
    for f in files:
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
