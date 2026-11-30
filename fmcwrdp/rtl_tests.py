"""RTL-vs-golden-model test flows (used by pytest and by scripts/rtl_report.py).

Every ``*_case`` function generates stimulus, compiles + runs the Icarus Verilog test-bench, reads the
RTL output back and compares it **bit for bit** with the Python model, returning a result dict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import cfar_theory, fxp, golden, roms, rtl
from .config import RadarConfig

ROOT = rtl.ROOT
WORK = rtl.BUILD / "work"


def _rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


# --------------------------------------------------------------------------------------------- FFT
def make_fft_input(kind: str, n_log2: int, w_in: int, nblk: int, seed: int):
    n = 1 << n_log2
    lim = 1 << (w_in - 1)
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.integers(-lim, lim, (nblk, n)), rng.integers(-lim, lim, (nblk, n))
    if kind == "fullscale":                      # worst-case amplitude growth
        xr = np.full((nblk, n), lim - 1)
        xi = np.full((nblk, n), -lim)
        xr[1::2], xi[1::2] = -lim, lim - 1
        return xr, xi
    if kind == "impulse":
        xr = np.zeros((nblk, n), dtype=np.int64)
        xi = np.zeros((nblk, n), dtype=np.int64)
        xr[:, 3], xi[:, 5 % n] = lim - 1, -lim
        return xr, xi
    if kind == "tone":
        t = np.arange(n)
        xr = np.round((lim - 1) * np.cos(2 * np.pi * 5 * t / n)).astype(np.int64)[None].repeat(nblk, 0)
        xi = np.round((lim - 1) * np.sin(2 * np.pi * 5 * t / n)).astype(np.int64)[None].repeat(nblk, 0)
        return xr, xi
    raise ValueError(kind)


def fft_case(n_log2: int, w_in: int, nblk: int, gaps: int = 0, kind: str = "random", tw_w: int = 16,
             seed: int = 1, stream: bool = False, tag: str = "fft") -> dict:
    n = 1 << n_log2
    work = WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    xr, xi = make_fft_input(kind, n_log2, w_in, nblk, seed)
    rtl.write_complex_hex(work / "in.mem", xr, xi, w_in)
    rom = roms.write_twiddle(work / "rom", n_log2, tw_w)
    top = "tb_fft_stream" if stream else "tb_fft_blk"
    params = dict(N_LOG2=n_log2, W_IN=w_in, TW_W=tw_w, NBLK=nblk)
    if not stream:
        params["GAPS"] = gaps
    vvp = rtl.compile_sim(top, rtl.FFT_SOURCES, work / "sim.vvp", params, {"TW_FILE": f'"{_rel(rom)}"'})
    out = rtl.run_sim(vvp, dict(IN=work / "in.mem", OUT=work / "out.txt"))
    got = rtl.read_ints(work / "out.txt", 3)
    er, ei = fxp.fft_sdf(xr, xi, n_log2, tw_w)
    res = dict(lines=rtl.tb_lines(out), n_out=int(got.shape[0]), expected_out=nblk * n)
    ok = got.shape[0] == nblk * n
    if ok:
        pos = got[:, 0].reshape(nblk, n)
        ok = bool((pos == np.arange(n)[None]).all() and (got[:, 1].reshape(nblk, n) == er).all()
                  and (got[:, 2].reshape(nblk, n) == ei).all())
    res["ok"] = ok
    res["kv"] = rtl.kv(res["lines"][-1]) if res["lines"] else {}
    return res


# --------------------------------------------------------------------------------------------- cmul
def cmul_case(a_w: int, b_w: int, frac: int, o_w: int, nvec: int = 2048, seed: int = 5, tag: str = "cmul") -> dict:
    work = WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    amax, bmax = 1 << (a_w - 1), 1 << (b_w - 1)
    ar, ai = rng.integers(-amax, amax, nvec), rng.integers(-amax, amax, nvec)
    br, bi = rng.integers(-bmax, bmax, nvec), rng.integers(-bmax, bmax, nvec)
    k = 0
    for a in (-amax, amax - 1):
        for b in (-amax, amax - 1):
            for c in (-bmax, bmax - 1):
                for d in (-bmax, bmax - 1):
                    ar[k], ai[k], br[k], bi[k] = a, b, c, d
                    k += 1
    dig = (2 * a_w + 2 * b_w + 3) // 4
    with open(work / "in.mem", "w") as f:
        for i in range(nvec):
            w = ((int(ar[i]) & ((1 << a_w) - 1)) << (a_w + 2 * b_w)) | ((int(ai[i]) & ((1 << a_w) - 1)) << (2 * b_w)) \
                | ((int(br[i]) & ((1 << b_w) - 1)) << b_w) | (int(bi[i]) & ((1 << b_w) - 1))
            f.write(f"{w:0{dig}x}\n")
    vvp = rtl.compile_sim("tb_cmul", rtl.CMUL_SOURCES, work / "sim.vvp",
                          dict(A_W=a_w, B_W=b_w, FRAC=frac, O_W=o_w, NVEC=nvec))
    out = rtl.run_sim(vvp, dict(IN=work / "in.mem", OUT=work / "out.txt"))
    got = rtl.read_ints(work / "out.txt", 3)
    ar, ai, br, bi = (x.astype(np.int64) for x in (ar, ai, br, bi))
    re = fxp.round_shift(ar * br - ai * bi, frac)
    im = fxp.round_shift(ar * bi + ai * br, frac)
    lo, hi = -(1 << (o_w - 1)), (1 << (o_w - 1)) - 1
    sat = ((re > hi) | (re < lo) | (im > hi) | (im < lo)).astype(int)
    ok = (got.shape[0] == nvec and (got[:, 0] == fxp.saturate(re, o_w)).all()
          and (got[:, 1] == fxp.saturate(im, o_w)).all() and (got[:, 2] == sat).all())
    return dict(ok=bool(ok), saturating_vectors=int(sat.sum()), lines=rtl.tb_lines(out))


# --------------------------------------------------------------------------------------------- CFAR
def cfar_case(pw: int, m_log2: int, g: int, t: int, aw: int, af: int, nrows: int, mode: int, gaps: int,
              kind: str, seed: int, min_pwr: int = 0, pfa: float = 1e-3, tag: str = "cfar") -> dict:
    m = 1 << m_log2
    work = WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    cfg = RadarConfig(n_log2=m_log2 + 1, nd_log2=max(2, int(np.ceil(np.log2(max(nrows, 2))))), cfar_g=g, cfar_t=t,
                      pw=pw, alpha_w=aw, alpha_f=af, cfar_mode=mode, pfa=pfa, min_pwr=min_pwr)
    rng = np.random.default_rng(seed)
    cap = (1 << pw) - 1
    if kind == "noise":
        x = rng.exponential(1000.0, (nrows, m))
    elif kind == "spikes":
        x = rng.exponential(500.0, (nrows, m))
        for r in range(nrows):
            x[r, rng.integers(0, m, 6)] *= rng.uniform(10, 200, 6)
    elif kind == "max":
        x = np.full((nrows, m), float(cap))
        x[:, m // 2] = 0
    elif kind == "zeros":
        x = np.zeros((nrows, m))
        x[:, m // 3] = 5
    elif kind == "ramp":
        x = np.arange(m)[None, :] * float(1 << (pw - 1 - m_log2)) + np.arange(nrows)[:, None]
    else:
        raise ValueError(kind)
    x = np.minimum(x.astype(np.int64), cap)
    a_full, a_edge = cfar_theory.design_alphas(mode, pfa, t, af, aw)
    rtl.write_hex(work / "in.mem", x, pw)
    vvp = rtl.compile_sim("tb_cfar", rtl.CFAR_SOURCES, work / "sim.vvp",
                          dict(PW=pw, M_LOG2=m_log2, G=g, T=t, AW=aw, AF=af, NROWS=nrows, GAPS=gaps))
    out = rtl.run_sim(vvp, dict(IN=work / "in.mem", OUT=work / "out.txt", MODE=mode, ALPHA_FULL=a_full,
                                ALPHA_EDGE=a_edge, MINP=min_pwr))
    got = rtl.read_ints(work / "out.txt", 5)
    thr, _, det = golden.cfar_stage(cfg, x, a_full, a_edge, mode, min_pwr)
    exp = np.stack([np.repeat(np.arange(nrows), m), np.tile(np.arange(m), nrows), x.ravel(), thr.ravel(),
                    det.ravel().astype(int)], axis=1)
    ok = got.shape == exp.shape and bool((got == exp).all())
    return dict(ok=ok, detections=int(det.sum()), lines=rtl.tb_lines(out))


# --------------------------------------------------------------------------------------------- top level
@dataclass
class TopFrame:
    rd_pwr: np.ndarray
    ct_re: np.ndarray
    ct_im: np.ndarray
    detections: np.ndarray


@dataclass
class TopRun:
    frames: List[TopFrame]
    frame_events: List[dict]
    status: int
    cycles: int
    detections_total: int
    lines: List[str] = field(default_factory=list)


def top_params(cfg: RadarConfig) -> dict:
    return dict(N_LOG2=cfg.n_log2, ND_LOG2=cfg.nd_log2, ADC_W=cfg.adc_bits, FRAC_W=cfg.frac_bits, TW_W=cfg.tw_w,
                WIN_FRAC=cfg.win_frac, MEM_W=cfg.mem_w, RNG_SHIFT=cfg.rng_shift, PW=cfg.pw, PSHIFT=cfg.pshift,
                CFAR_G=cfg.cfar_g, CFAR_T=cfg.cfar_t, AW=cfg.alpha_w, AF=cfg.alpha_f)


def top_case(cfg: RadarConfig, adc_i: np.ndarray, adc_q: np.ndarray, alphas, tag: str, adc_div: int = 1,
             chirp_cyc: Optional[int] = None, dump_ct: bool = True, read_state: bool = True) -> TopRun:
    """Run ``adc_*`` of shape (frames, N_D, N) through the RTL; return the dumped RTL state.

    ``read_state=False`` skips parsing the memory dumps (for protocol-violation tests where they contain ``x``)."""
    nframes = adc_i.shape[0]
    work = WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    paths = roms.ensure_for_config(cfg, work / "rom")
    rtl.write_hex(work / "adc_i.mem", adc_i, cfg.adc_bits)
    rtl.write_hex(work / "adc_q.mem", adc_q, cfg.adc_bits)
    n = cfg.n_samples
    if chirp_cyc is None:
        chirp_cyc = n * adc_div + 3 * n + 200
    params = top_params(cfg)
    params.update(NFRAMES=nframes, ADC_DIV=adc_div, CHIRP_CYC=chirp_cyc, DUMP_CT=int(dump_ct))
    defines = {"RDP_TW_FILE_R": f'"{_rel(paths["tw_range"])}"', "RDP_TW_FILE_D": f'"{_rel(paths["tw_doppler"])}"',
               "RDP_WIN_FILE_R": f'"{_rel(paths["win_range"])}"', "RDP_WIN_FILE_D": f'"{_rel(paths["win_doppler"])}"'}
    vvp = rtl.compile_sim("tb_top", rtl.TOP_SOURCES, work / "sim.vvp", params, defines)
    out = rtl.run_sim(vvp, dict(ADC_I=work / "adc_i.mem", ADC_Q=work / "adc_q.mem", PREFIX=work / "out",
                                MODE=cfg.cfar_mode, ALPHA_FULL=alphas[0], ALPHA_EDGE=alphas[1],
                                MINPWR=cfg.min_pwr, CLUTTER=int(cfg.clutter_en)))
    lines = rtl.tb_lines(out)
    det_all = rtl.read_ints(work / "out_det.txt", 5) if read_state else np.zeros((0, 5), dtype=np.int64)
    frames = []
    for f in range(nframes if read_state else 0):
        rd = rtl.read_ints(work / f"out_rd{f}.txt", 1).reshape(cfg.n_chirps, cfg.n_rbins)
        if dump_ct:
            w = rtl.read_hex_unsigned(work / f"out_ct{f}.txt")
            re = fxp.to_signed(w >> cfg.mem_w, cfg.mem_w).reshape(cfg.n_rbins, cfg.n_chirps).T
            im = fxp.to_signed(w & ((1 << cfg.mem_w) - 1), cfg.mem_w).reshape(cfg.n_rbins, cfg.n_chirps).T
        else:
            re = im = np.zeros((0, 0), dtype=np.int64)
        frames.append(TopFrame(rd, re, im, det_all[det_all[:, 0] == f][:, 1:]))
    events = [rtl.kv(ln) for ln in lines if ln.startswith("TB_FRAME")]
    done = [rtl.kv(ln) for ln in lines if ln.startswith("TB_DONE")]
    return TopRun(frames, events, int(done[0]["status"]) if done else -1, int(done[0]["cycles"]) if done else -1,
                  int(done[0]["detections"]) if done else -1, lines)


def compare_top(cfg: RadarConfig, adc_i: np.ndarray, adc_q: np.ndarray, run: TopRun, alphas, check_ct: bool = True) -> dict:
    """Bit-exact comparison of every dumped RTL state against the golden model."""
    res = dict(frames=[], all_ok=True)
    for f, fr in enumerate(run.frames):
        g = golden.process_frame(cfg, adc_i[f], adc_q[f], alphas)
        ok_rd = bool((fr.rd_pwr == g.rd_pwr).all())
        ok_ct = (bool((fr.ct_re == g.ct_re).all() and (fr.ct_im == g.ct_im).all())) if check_ct else True
        ok_det = fr.detections.shape == g.detections.shape and bool((fr.detections == g.detections).all())
        res["frames"].append(dict(frame=f, ok_corner_turn=ok_ct, ok_rd_map=ok_rd, ok_detections=ok_det,
                                  n_detections=int(len(g.detections)), n_rtl_detections=int(len(fr.detections))))
        res["all_ok"] &= ok_rd and ok_ct and ok_det
    return res
