"""Unit-level RTL regression: every module is simulated in Icarus Verilog and compared bit-exactly with the model."""
import hashlib

import pytest

from fmcwrdp import rtl_tests as T

pytestmark = pytest.mark.rtl


# --------------------------------------------------------------------------------------------- FFT
@pytest.mark.parametrize("n_log2,w_in,nblk,gaps,tw_w", [
    (3, 8, 3, 0, 16),       # smallest size, back-to-back samples
    (6, 12, 4, 0, 16),
    (6, 12, 4, 1, 16),      # random idle cycles between samples (valid-gating)
    (5, 10, 3, 1, 18),      # different twiddle width
    (7, 16, 3, 1, 12),      # Doppler-style 16-bit input, narrow twiddles
    (9, 14, 2, 1, 16),      # the range-FFT size
])
def test_fft_block_mode_bit_exact(n_log2, w_in, nblk, gaps, tw_w):
    r = T.fft_case(n_log2, w_in, nblk, gaps, tw_w=tw_w, tag=f"fft_{n_log2}_{w_in}_{gaps}_{tw_w}")
    assert r["ok"], r["lines"]
    assert r["kv"]["xcount"] == 0 and r["kv"]["err_overrun"] == 0 and r["kv"]["blocks"] == nblk


@pytest.mark.parametrize("kind", ["fullscale", "impulse", "tone"])
def test_fft_corner_case_stimuli(kind):
    r = T.fft_case(6, 12, 4, 0, kind=kind, tag=f"fft_kind_{kind}")
    assert r["ok"], r["lines"]


def test_fft_streams_one_sample_per_clock():
    n_log2, nblk = 6, 6
    r = T.fft_case(n_log2, 12, nblk, stream=True, tag="fft_stream")
    assert r["ok"], r["lines"]
    kv = r["kv"]
    assert kv["outputs"] == nblk * (1 << n_log2)
    assert kv["span"] == kv["outputs"] and kv["gaps_in_span"] == 0      # contiguous valid output: full throughput
    assert kv["first_out_cycle"] < (1 << n_log2) + 6 * n_log2 + 40       # latency ~ N + pipeline


# --------------------------------------------------------------------------------------------- cmul
@pytest.mark.parametrize("a_w,b_w,frac,o_w", [(14, 16, 14, 14), (24, 16, 14, 24), (10, 12, 10, 10), (20, 18, 16, 22)])
def test_cmul_bit_exact_including_saturation(a_w, b_w, frac, o_w):
    r = T.cmul_case(a_w, b_w, frac, o_w, tag=f"cmul_{a_w}_{b_w}_{frac}_{o_w}")
    assert r["ok"], r["lines"]
    if o_w <= a_w and frac == b_w - 2:
        assert r["saturating_vectors"] > 0           # the saturation path was exercised


# --------------------------------------------------------------------------------------------- CFAR
CFAR_KINDS = ["noise", "spikes", "max", "zeros", "ramp"]


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("kind", CFAR_KINDS)
def test_cfar_modes_bit_exact(mode, kind):
    r = T.cfar_case(pw=32, m_log2=6, g=2, t=8, aw=24, af=16, nrows=4, mode=mode,
                    gaps=1 if kind == "noise" else 0, kind=kind, seed=11, tag=f"cfar_{mode}_{kind}")
    assert r["ok"], r["lines"]


@pytest.mark.parametrize("kwargs", [
    dict(pw=32, m_log2=6, g=3, t=16, aw=24, af=16, nrows=3, mode=0, gaps=1, kind="spikes", seed=2),     # T = 16 (max)
    dict(pw=24, m_log2=5, g=0, t=1, aw=24, af=12, nrows=3, mode=1, gaps=0, kind="noise", seed=4, pfa=1e-1),  # T = 1, G = 0
    dict(pw=32, m_log2=6, g=1, t=4, aw=24, af=16, nrows=4, mode=2, gaps=0, kind="spikes", seed=9, min_pwr=100000),
])
def test_cfar_parameter_extremes_bit_exact(kwargs):
    tag = "cfar_ext_" + hashlib.md5(repr(sorted(kwargs.items())).encode()).hexdigest()[:8]
    r = T.cfar_case(tag=tag, **kwargs)
    assert r["ok"], r["lines"]
