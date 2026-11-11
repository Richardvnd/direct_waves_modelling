import importlib.util, numpy as np, qnm
from multiprocessing import Pool
from core import light_ring
spec = importlib.util.spec_from_file_location("cal", "0_calibration.py"); cal = importlib.util.module_from_spec(spec); spec.loader.exec_module(cal)
seq = qnm.modes_cache(s=-2, l=2, m=2, n=0)
s = np.arange(-20, 35, 0.1)
def job(args):
    c, sp, chirp = args
    w = seq(a=c)[0]; gB = -w.imag
    # optional BOB-like frequency rise: from 0.8 Re w at early times to Re w, tanh over 1/gB
    f = w.real * (1 - 0.1 * (1 - np.tanh(gB * (s - sp)))) if chirp else w.real * np.ones_like(s)
    ph = np.cumsum(f) * (s[1] - s[0]); ph -= np.interp(0, s, ph)
    h = 1 / np.cosh(gB * (s - sp)) * np.exp(-1j * ph)
    x = cal.calibrate([(s, h, c)])[0]
    lam = -light_ring(c).imag
    return c, sp, chirp, x, -x[1] * lam / x[2], 1 / np.sqrt(x[2]), 1 / gB, np.exp(cal.cost(x, [(s, h, c)])), np.exp(cal.cost(None, [(s, h, c)]))
jobs = [(c, sp, ch) for c in (0.1, 0.5, 0.86) for sp in (0.0, -5.0) for ch in (False, True)]
with Pool(12) as p:
    for c, sp, ch, x, ss, sg, tb, r, r0 in p.map(job, jobs):
        print(f"chi {c:.2f} s_p {sp:+.0f} chirp {ch:d} | a,b,g = {x[0]:.3f} {x[1]:.3f} {x[2]:.5f} | s* {ss:6.1f} sigma {sg:5.1f} (1/|Im w220| {tb:4.1f}) | resid {r:.1e} (QNM only {r0:.1e})")
