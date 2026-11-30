"""Command-line tooling smoke tests."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_gen_roms_custom_configuration(tmp_path):
    out = tmp_path / "rom_x"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_roms.py"), "--out", str(out), "--n-log2", "5",
                        "--nd-log2", "3", "--tw-w", "14", "--window", "hamming"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    names = sorted(p.name for p in out.iterdir())
    assert names == ["twiddle_n32_w14.mem", "twiddle_n8_w14.mem", "win_hamming_n32_q15.mem", "win_hamming_n8_q15.mem"]
    assert len((out / "twiddle_n32_w14.mem").read_text().split()) == 16        # N/2 entries
    assert len((out / "win_hamming_n32_q15.mem").read_text().split()) == 32     # N entries
