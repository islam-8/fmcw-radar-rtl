"""Frame-level RTL regression: corner-turn memory, range-Doppler power map and detection list are compared
bit-exactly with the golden model for every frame."""
import numpy as np
import pytest

from fmcwrdp import cfar_theory, golden, scene
from fmcwrdp import rtl_tests as T
from fmcwrdp.config import DEFAULT, RadarConfig

pytestmark = pytest.mark.rtl

MINI = RadarConfig(n_log2=6, nd_log2=4, rng_shift=3, t_chirp=6.4e-6, t_pri=8e-6, pfa=1e-3)


def mini_frames(cfg, nframes=2, seed=3):
    """Bin-centred targets (one on the single-sided range edge), a static clutter line and a DC offset."""
    pg = cfg.processing_gain_db()
    cells = [(8, 5, 28 - pg), (20, 11, 28 - pg), (14, 2, 28 - pg), (12, 8, 32 - pg)]   # last one: zero Doppler
    rng = np.random.default_rng(seed)
    fr = [scene.tone_frame(cfg, cells, 4.0, rng) for _ in range(nframes)]
    lo, hi = -(1 << (cfg.adc_bits - 1)), (1 << (cfg.adc_bits - 1)) - 1
    ai = np.clip(np.stack([f[0] for f in fr]) + 20, lo, hi)
    aq = np.clip(np.stack([f[1] for f in fr]) - 15, lo, hi)
    return ai, aq


@pytest.mark.parametrize("mode,clutter,adc_div", [
    (0, True, 1), (1, True, 1), (2, True, 1),      # CA / GO / SO
    (0, False, 1), (2, False, 1),                  # without static-clutter removal
    (0, True, 10),                                 # real-time ADC cadence: 1 sample per 10 clocks
])
def test_mini_configuration_bit_exact(mode, clutter, adc_div):
    cfg = MINI.with_(cfar_mode=mode, clutter_en=clutter)
    ai, aq = mini_frames(cfg)
    alphas = cfar_theory.alphas_for(cfg)
    run = T.top_case(cfg, ai, aq, alphas, tag=f"mini_{mode}_{int(clutter)}_{adc_div}", adc_div=adc_div)
    cmp = T.compare_top(cfg, ai, aq, run, alphas)
    assert cmp["all_ok"], cmp
    assert run.status == 0, run.lines
    assert run.detections_total > 0 and all(f["n_detections"] > 0 for f in cmp["frames"])      # CFAR path is exercised
    # static clutter line is visible without removal and suppressed with it (model-level expectation)
    g = golden.process_frame(cfg, ai[0], aq[0], alphas)
    assert bool(g.det_mask[cfg.n_chirps // 2, 12]) == (not clutter)


def test_protocol_violation_is_flagged_not_silent():
    """A chirp period shorter than the FFT flush time must raise err_range_overrun (status bit 2)."""
    cfg = MINI
    ai, aq = mini_frames(cfg, nframes=1)
    run = T.top_case(cfg, ai, aq, cfar_theory.alphas_for(cfg), tag="mini_overrun", adc_div=1,
                     chirp_cyc=cfg.n_samples + 20, dump_ct=False, read_state=False)
    assert run.status & 0b000100, run.lines


@pytest.mark.slow
def test_default_configuration_bit_exact_two_frames():
    """Full-size design (512 samples x 64 chirps), demo scene with static clutter and DC offset, two frames
    back-to-back (exercises the ping-pong corner-turn banks)."""
    cfg = DEFAULT
    rng = np.random.default_rng(3)
    tg = scene.demo_targets() + scene.demo_clutter()
    fr = [scene.synth_frame(cfg, tg, 4.0, rng, dc=(30, -20)) for _ in range(2)]
    ai, aq = np.stack([f[0] for f in fr]), np.stack([f[1] for f in fr])
    alphas = cfar_theory.alphas_for(cfg)
    run = T.top_case(cfg, ai, aq, alphas, tag="default_2frames")
    cmp = T.compare_top(cfg, ai, aq, run, alphas)
    assert cmp["all_ok"], cmp
    assert run.status == 0 and run.detections_total > 10
    for ev in run.frame_events:                       # all stage hand-offs happened, in order
        assert ev["last_adc"] < ev["frame_ready"] < ev["dop_done"] < ev["frame_done"]
