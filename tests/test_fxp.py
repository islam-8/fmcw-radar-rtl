"""Fixed-point primitives, ROM images and the bit-exact FFT model (pure Python, fast)."""
import numpy as np
import pytest

from fmcwrdp import fxp, roms


def test_round_shift_is_round_half_up():
    x = np.arange(-9, 10)
    assert (fxp.round_shift(x, 1) == np.floor((x + 1) / 2)).all()
    assert (fxp.round_shift(x, 2) == np.floor((x + 2) / 4)).all()
    assert (fxp.round_shift(x, 0) == x).all()
    assert fxp.round_shift(np.array([5]), 1)[0] == 3 and fxp.round_shift(np.array([-5]), 1)[0] == -2   # .5 -> up


def test_saturate_and_count():
    x = np.array([-40000, -32768, -1, 0, 32767, 32768, 99999])
    assert (fxp.saturate(x, 16) == [-32768, -32768, -1, 0, 32767, 32767, 32767]).all()
    assert fxp.sat_count(x, 16) == 3


def test_twos_complement_roundtrip():
    x = np.arange(-2048, 2048)
    assert (fxp.to_signed(fxp.to_unsigned(x, 12), 12) == x).all()


def test_bitrev():
    assert list(fxp.bitrev(np.arange(8), 3)) == [0, 4, 2, 6, 1, 5, 3, 7]
    x = np.arange(512)
    assert (fxp.bitrev(fxp.bitrev(x, 9), 9) == x).all()


@pytest.mark.parametrize("tw_w", [12, 16, 18])
def test_twiddle_table_exact_points_and_unit_magnitude(tw_w):
    one = 1 << (tw_w - 2)
    wr, wi = fxp.twiddle_table(6, tw_w)
    assert (wr[0], wi[0]) == (one, 0)                           # W^0 = 1 exactly
    assert (wr[16], wi[16]) == (0, -one)                        # W^(N/4) = -j exactly
    assert wr[8] == -wi[8] == int(np.floor(one / np.sqrt(2) + 0.5))
    assert np.max(np.abs(np.hypot(wr, wi) - one)) <= 1.0        # quantised magnitude within 1 LSB


def test_window_tables():
    h = fxp.window_table("hann", 64)
    assert h[0] == 0 and h[32] == 1 << 15 and (h[1:] == h[:0:-1]).all()      # periodic Hann, symmetric about N/2
    assert (fxp.window_table("rect", 16) == 1 << 15).all()
    assert fxp.window_table("blackmanharris", 64).max() == 1 << 15
    assert abs(fxp.window_table("hamming", 64)[0] / 32768 - 0.08) < 1e-3
    with pytest.raises(ValueError):
        fxp.window_float("nope", 8)


@pytest.mark.parametrize("n_log2,w_in", [(6, 12), (9, 14)])
def test_fft_matches_exact_fft_within_rounding(n_log2, w_in):
    n = 1 << n_log2
    rng = np.random.default_rng(3)
    lim = 1 << (w_in - 1)
    xr, xi = rng.integers(-lim, lim, (8, n)), rng.integers(-lim, lim, (8, n))
    yr, yi = fxp.fft_sdf(xr, xi, n_log2, 16)
    ref = np.fft.fft(xr + 1j * xi, axis=-1)[:, fxp.bitrev(np.arange(n), n_log2)]
    sqnr = 10 * np.log10(np.mean(np.abs(ref) ** 2) / np.mean(np.abs(yr + 1j * yi - ref) ** 2))
    assert sqnr > 65.0


def test_fft_natural_order_helper():
    rng = np.random.default_rng(4)
    xr, xi = rng.integers(-500, 500, (2, 64)), rng.integers(-500, 500, (2, 64))
    nr, ni = fxp.fft_natural(xr, xi, 6, 16)
    assert np.max(np.abs(nr + 1j * ni - np.fft.fft(xr + 1j * xi, axis=-1))) < 8.0


@pytest.mark.parametrize("kind", ["fullscale", "alternating", "random"])
def test_fft_never_overflows_the_growth_width(kind):
    """The hardware word is w_in + L + 1 bits; the model's largest intermediate must fit it (no saturation logic needed)."""
    L, w = 9, 12
    n = 1 << L
    lim = 1 << (w - 1)
    rng = np.random.default_rng(5)
    if kind == "fullscale":
        xr, xi = np.full((1, n), lim - 1), np.full((1, n), lim - 1)
    elif kind == "alternating":
        s = np.where(np.arange(n) % 2 == 0, 1, -1)
        xr, xi = (s * (lim - 1))[None, :], (s * -lim)[None, :]
    else:
        xr, xi = rng.integers(-lim, lim, (64, n)), rng.integers(-lim, lim, (64, n))
    _, _, peak = fxp.fft_sdf(xr, xi, L, 16, return_peak=True)
    assert peak < (1 << (fxp.fft_out_width(w, L) - 1))


def test_fft_impulse_and_tone():
    n_log2, n = 6, 64
    xr = np.zeros((1, n), dtype=np.int64)
    xi = np.zeros((1, n), dtype=np.int64)
    xr[0, 0] = 1000
    yr, yi = fxp.fft_sdf(xr, xi, n_log2)
    assert (yr == 1000).all() and (yi == 0).all()                     # flat spectrum
    k0 = 5
    t = np.arange(n)
    xr = np.round(1000 * np.cos(2 * np.pi * k0 * t / n)).astype(np.int64)[None]
    xi = np.round(1000 * np.sin(2 * np.pi * k0 * t / n)).astype(np.int64)[None]
    yr, yi = fxp.fft_sdf(xr, xi, n_log2)
    mag = np.hypot(yr, yi)[0]
    assert np.argmax(mag) == fxp.bitrev(np.array([k0]), n_log2)[0]    # peak at the bit-reversed position of bin k0
    assert mag.max() > 0.99 * 1000 * n


def test_committed_rom_images_are_up_to_date():
    for fn, text in roms.default_set().items():
        assert (roms.ROM_DIR / fn).read_text() == text, f"rom/{fn} is stale - run scripts/gen_roms.py"
