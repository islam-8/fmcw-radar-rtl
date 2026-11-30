"""Golden chain, CFAR theory and detection physics (pure Python)."""
import numpy as np
import pytest

from fmcwrdp import calibrate, cfar_theory as ct, detect, fxp, golden, scene
from fmcwrdp.config import C0, CFAR_CA, CFAR_GO, CFAR_SO, DEFAULT, RadarConfig


def test_derived_waveform_quantities():
    c = DEFAULT
    assert c.n_rbins == 256 and c.n_chirps == 64
    assert c.range_res == pytest.approx(C0 / (2 * 200e6))
    assert c.max_range == pytest.approx(256 * c.range_res)
    assert c.vel_res == pytest.approx(c.wavelength / (2 * 64 * 64e-6))
    assert c.vel_max == pytest.approx(c.wavelength / (4 * 64e-6))
    assert c.fs == pytest.approx(10e6)
    assert c.processing_gain_db() == pytest.approx(41.633, abs=0.01)
    assert c.w_rng_out == 24 and c.w_dop_out == 23


def test_invalid_configurations_rejected():
    with pytest.raises(ValueError):
        RadarConfig(n_log2=4, cfar_t=8)            # too few range bins for the CFAR window
    with pytest.raises(ValueError):
        RadarConfig(pfa=0.0)
    with pytest.raises(ValueError):
        RadarConfig(win_range="triangle")


def brute_force_cfar(pwr, g, t, alpha_full, alpha_edge, af, mode, min_pwr):
    nd, m = pwr.shape
    p = g + t
    thr = np.zeros((nd, m), dtype=np.int64)
    det = np.zeros((nd, m), dtype=bool)
    for d in range(nd):
        for c in range(m):
            lead = [pwr[d, i] for i in range(c - p, c - g)] if c - p >= 0 else None
            lag = [pwr[d, i] for i in range(c + g + 1, c + p + 1)] if c + p <= m - 1 else None
            if lead is not None and lag is not None:
                sl, sg = int(sum(lead)), int(sum(lag))
                ref = {CFAR_CA: sl + sg, CFAR_GO: max(sl, sg), CFAR_SO: min(sl, sg)}[mode]
                alpha = alpha_full
            elif lead is not None or lag is not None:
                ref = int(sum(lead if lead is not None else lag))
                alpha = alpha_edge
            else:
                continue
            thr[d, c] = (ref * alpha) >> af
            det[d, c] = pwr[d, c] > thr[d, c] and pwr[d, c] >= min_pwr
    return thr, det


@pytest.mark.parametrize("mode", [CFAR_CA, CFAR_GO, CFAR_SO])
@pytest.mark.parametrize("g,t", [(2, 5), (0, 3), (3, 4)])
def test_vectorised_cfar_equals_definition(mode, g, t):
    cfg = RadarConfig(n_log2=6, nd_log2=3, cfar_g=g, cfar_t=t, cfar_mode=mode, pfa=1e-2)
    rng = np.random.default_rng(10 + mode)
    pwr = rng.exponential(1000.0, (8, cfg.n_rbins)).astype(np.int64)
    pwr[3, 10] *= 80
    pwr[5, 20] *= 50
    a_full, a_edge = ct.alphas_for(cfg)
    min_pwr = 1500
    thr, avail, det = golden.cfar_stage(cfg, pwr, a_full, a_edge, mode, min_pwr)
    thr_b, det_b = brute_force_cfar(pwr, g, t, a_full, a_edge, cfg.alpha_f, mode, min_pwr)
    valid = np.broadcast_to(avail[None, :], thr.shape)
    assert (thr[valid] == thr_b[valid]).all()
    assert (det == det_b).all() and det.any()


@pytest.mark.parametrize("mode", [CFAR_CA, CFAR_GO, CFAR_SO])
def test_iid_threshold_design_on_exponential_cells(mode):
    n, pfa, trials = 8, 1e-3, 600_000
    rng = np.random.default_rng(21)
    x = rng.exponential(1.0, (trials, 2 * n + 1))
    lead, lag, cut = x[:, :n].sum(1), x[:, n + 1:].sum(1), x[:, n]
    ref = {CFAR_CA: lead + lag, CFAR_GO: np.maximum(lead, lag), CFAR_SO: np.minimum(lead, lag)}[mode]
    measured = np.mean(cut > ct.solve_beta(mode, pfa, n) * ref)
    sigma = np.sqrt(pfa * trials)
    assert abs(measured * trials - pfa * trials) < 4.5 * sigma


def test_pfa_closed_forms_are_consistent():
    assert ct.pfa_ca(ct.solve_beta(CFAR_CA, 1e-5, 8), 16) == pytest.approx(1e-5, rel=1e-9)
    for mode, fn in ((CFAR_GO, ct.pfa_go), (CFAR_SO, ct.pfa_so)):
        b = ct.solve_beta(mode, 1e-4, 8)
        assert fn(b, 8) == pytest.approx(1e-4, rel=1e-6)
    # at an equal factor beta the reference sum shrinks from CA (16 cells) to GO (larger half) to SO (smaller half),
    # so the threshold drops and the false-alarm probability rises in that order
    assert ct.pfa_ca(1.0, 16) < ct.pfa_go(1.0, 8) < ct.pfa_so(1.0, 8)
    with pytest.raises(ValueError):
        ct.quantise_alpha(1e9, 16, 24)


def test_window_correlation_theory():
    lam = ct.window_corr_eigs("hann", 512, 15, 8)
    assert lam.sum() == pytest.approx(8.0, rel=1e-3)                                 # trace = T
    # sum of squared eigenvalues = Frobenius norm: T + 2[(T-1) r1^2 + (T-2) r2^2], r1 = 2/3, r2 = 1/6 for Hann
    assert (lam ** 2).sum() == pytest.approx(8 + 2 * (7 * (2 / 3) ** 2 + 6 * (1 / 6) ** 2), rel=2e-3)
    assert np.allclose(ct.window_corr_eigs("rect", 512, 15, 8), 1.0)                 # rect: independent cells
    b_iid = ct.solve_beta(CFAR_CA, 1e-5, 8)
    assert ct.beta_ca_corr(1e-5, np.ones(8), 2) == pytest.approx(b_iid, rel=1e-9)    # reduces to the i.i.d. design
    assert ct.beta_ca_corr(1e-5, lam, 2) > 1.2 * b_iid                                # Hann needs a higher threshold
    assert ct.pfa_ca_corr(b_iid, lam, 2) > 4 * 1e-5                                  # ... otherwise Pfa is >4x too high


def test_pd_theory_sanity():
    b = ct.solve_beta(CFAR_CA, 1e-5, 8)
    pd = ct.pd_ca_swerling0([8, 12, 14.2, 16, 20], b, 16)
    assert (np.diff(pd) > 0).all() and pd[0] < 0.1 and pd[-1] > 0.999
    assert 0.88 < ct.pd_ca_swerling0(14.3, b, 16)[0] < 0.92
    # window-correlated references cost detection probability at equal SNR
    lam = ct.window_corr_eigs("hann", 512, 15, 8)
    bc = ct.beta_ca_corr(1e-5, lam, 2)
    assert ct.pd_ca_corr_mc(14.3, bc, lam, 2, n=200_000)[0] < ct.pd_ca_swerling0(14.3, b, 16)[0] - 0.1


def test_calibration_hits_target_pfa_on_the_chain():
    cfg = DEFAULT.with_(pfa=1e-3, cfar_mode=CFAR_SO)
    alphas = calibrate.calibrated_alphas(cfg, n_frames=60, seed=1, use_cache=False)
    m = calibrate.measure_pfa(cfg, alphas, n_frames=60, seed=2)
    assert 0.8e-3 < m["pfa_interior"] < 1.25e-3
    iid = calibrate.measure_pfa(cfg, ct.alphas_for(cfg), n_frames=30, seed=2)
    assert iid["pfa_interior"] > 2.0e-3                      # SO + Hann with i.i.d. design: >2x too many false alarms


def test_rectangular_window_validates_the_iid_theory_on_the_full_chain():
    cfg = DEFAULT.with_(win_range="rect", win_doppler="rect", pfa=1e-3)
    m = calibrate.measure_pfa(cfg, ct.alphas_for(cfg), n_frames=80, seed=3)
    assert 0.85e-3 < m["pfa_interior"] < 1.15e-3


def test_measured_processing_gain_matches_analytic():
    cfg = DEFAULT
    peak, noise = [], []
    for f in range(16):
        rng = np.random.default_rng(600 + f)
        ai, aq = scene.tone_frame(cfg, [(100, 20, -12.0)], 4.0, rng)
        p = golden.process_frame(cfg, ai, aq).rd_pwr.astype(float)
        peak.append(p[20, 100])
        mask = np.ones_like(p, bool)
        mask[17:24, 97:104] = False
        mask[cfg.n_chirps // 2 - 2:cfg.n_chirps // 2 + 3, :] = False
        noise.append(p[mask].mean())
    gain = 10 * np.log10((np.mean(peak) - np.mean(noise)) / np.mean(noise)) + 12.0
    assert -0.6 < gain - cfg.processing_gain_db() < 0.15          # 16-bit corner-turn word costs ~0.25 dB


def _scene_frame(cfg, targets, seed=1, dc=(0.0, 0.0)):
    return scene.synth_frame(cfg, targets, 4.0, np.random.default_rng(seed), dc=dc)


def test_physical_target_localisation_and_sign_convention():
    cfg = DEFAULT.with_(cfar_mode=CFAR_SO, pfa=1e-4)
    alphas = ct.alphas_for(cfg)
    for v in (+10.0, -10.0):
        tg = [scene.Target(60.0, v, -12.0, phase=0.3)]
        ai, aq = _scene_frame(cfg, tg, seed=7)
        r = golden.process_frame(cfg, ai, aq, alphas)
        est = detect.extract_targets(cfg, r.rd_pwr, r.det_mask, r.thr)
        assert len(est) >= 1
        e = max(est, key=lambda x: x.power)
        assert abs(e.range_m - scene.reference_range(cfg, tg[0])) < 0.08 and abs(e.velocity_mps - v) < 0.08
        assert (e.d_bin > cfg.n_chirps / 2) == (v > 0)            # receding target -> positive-velocity half


def test_range_doppler_coupling_is_compensated():
    cfg = DEFAULT.with_(cfar_mode=CFAR_SO, pfa=1e-4)
    tg = [scene.Target(90.0, 40.0, -12.0, phase=1.0)]
    ai, aq = _scene_frame(cfg, tg, seed=8)
    r = golden.process_frame(cfg, ai, aq, ct.alphas_for(cfg))
    e = max(detect.extract_targets(cfg, r.rd_pwr, r.det_mask, r.thr), key=lambda x: x.power)
    uncompensated = e.r_bin * cfg.range_res
    ref = scene.reference_range(cfg, tg[0])
    assert abs(uncompensated - ref) > 0.2           # coupling v*fc/S = 0.25 m would be a bias
    assert abs(e.range_m - ref) < 0.08


def test_static_clutter_and_dc_are_removed():
    cfg = DEFAULT
    tg = [scene.Target(40.0, 0.0, 15.0, phase=0.2), scene.Target(2.0, 0.0, 25.0, phase=1.1)]
    ai, aq = _scene_frame(cfg, tg, seed=9, dc=(120.0, -90.0))
    on = golden.process_frame(cfg, ai, aq)
    off = golden.process_frame(cfg.with_(clutter_en=False), ai, aq)
    dc_row = cfg.n_chirps // 2
    ratio_db = 10 * np.log10(off.rd_pwr[dc_row].max() / max(on.rd_pwr[dc_row].max(), 1))
    assert ratio_db > 45.0
    assert on.det_mask[dc_row].sum() == 0 and off.det_mask[dc_row].sum() > 0


def test_closely_spaced_targets_masking_and_so_recovery():
    """CA-CFAR masks a twin 3 bins away (the classic failure), SO-CFAR detects both."""
    tg = [scene.Target(88.0, 3.0, -16.0, phase=0.4), scene.Target(90.2, 3.0, -16.0, phase=2.0)]
    found = {}
    for mode in (CFAR_CA, CFAR_SO):
        cfg = DEFAULT.with_(cfar_mode=mode, pfa=1e-4)
        ai, aq = _scene_frame(cfg, tg, seed=12)
        r = golden.process_frame(cfg, ai, aq, ct.alphas_for(cfg))
        est = detect.extract_targets(cfg, r.rd_pwr, r.det_mask, r.thr)
        found[mode] = sum(j is not None for _, j in detect.match_targets(tg, est))
    assert found[CFAR_SO] == 2 and found[CFAR_CA] < 2
