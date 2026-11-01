"""Is the extra term really there, or would QNMs alone produce it? Injection test.

For each run, three (2,2) news signals are analysed identically (free damped term alongside S1, T = 15 M_f):
  NR     the simulation itself;
  QNM    a QNM-only signal: the least-squares fit of NR with prograde n <= 7, (2,2,0/1,-) and (3,2,0) at t0 = 0
         (T = 100 M_f), which matches NR at t >= 0 closely but has no extra term by construction;
  QNM+DW the least-squares fit of NR with S1 plus a damped term at the light-ring frequency of arXiv:2610.25176, so
         the extra term's frequency is known.
Each is given the same draw of the GP noise. Writes results/3_injection_<sim>.pkl.
"""

import sys

import numpy as np

import bayrnr
import core

SIMS = sys.argv[1:] or ["SXS:BBH_ExtCCE:0004", "SXS:BBH:2483", "SXS:BBH:0305", "SXS:BBH_ExtCCE:0010"]
S1 = [(2, 2, 0, 1), (2, 2, 0, -1), (2, 2, 1, 1), (2, 2, 1, -1), (3, 2, 0, 1)]
FULL = [(2, 2, n, 1) for n in range(8)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]
T0S = np.arange(0.0, 15.1, 1.0)          # M_f
T_FIT, T_TRUTH, T_START = 15.0, 100.0, -1.0
GRID = core.frequency_grid(re=(0.1, 1.3), im=(0.0, 1.2), n=(241, 241))

for sim in SIMS:
    wf, K = core.load(sim), core.noise(sim)
    Mf, chif = wf.Mf, wf.chif
    t = np.asarray(wf.times)
    keep = t >= T_START * Mf
    t = t[keep]
    nr = np.asarray(wf[(2, 2)])[keep]
    tm = t / Mf                                             # M_f units for the least-squares helpers
    w_full = core.mode_omegas(FULL, chif)
    C_full, mm_full = core.ls_fit(tm, nr, w_full, 0.0, T_TRUTH, 1.0)
    w_dw = core.dw_lr(chif)
    w_s1dw = core.mode_omegas(S1, chif) + [w_dw]
    C_s1dw, mm_s1dw = core.ls_fit(tm, nr, w_s1dw, 0.0, T_TRUTH, 1.0)
    signals = {"NR": nr,
               "QNM": core.evaluate(tm, C_full, w_full, 0.0, 1.0),
               "QNM+DW": core.evaluate(tm, C_s1dw, w_s1dw, 0.0, 1.0)}
    # One GP noise draw on [t0_min, t_end] (the (2,2) covariance of the noise model).
    rng = np.random.default_rng(1)
    cov = np.asarray(K.covariance(t, [(2, 2)], slice(None))[0])
    L = np.linalg.cholesky(cov + 1e-12 * np.max(np.diag(cov)) * np.eye(len(t)))
    draw = L @ rng.normal(size=len(t)) + 1j * (L @ rng.normal(size=len(t)))
    out = dict(sim=sim, Mf=Mf, chif=chif, t0=T0S, x=GRID[1], y=GRID[2], w_dw=w_dw, mm_full=mm_full, mm_s1dw=mm_s1dw,
               C_s1dw=C_s1dw, grids={})
    for name, s in signals.items():
        for noisy in (False, True):
            data = bayrnr.Waveform(t, {(2, 2): s + (draw if noisy else 0)}, Mf=Mf, chif=chif, kind="news")
            for t0 in T0S:
                g = core.extra_term_grid(data, S1, t0 * Mf, T_FIT * Mf, K, GRID[0])
                out["grids"][(name, noisy, t0)] = dict(dchi2=g["dchi2"].astype(np.float32),
                                                       dlogL=g["dlogL"].astype(np.float32), chi2_qnm=g["chi2_qnm"])
        print(sim, name, flush=True)
    core.save(out, f"3_injection_{sim.split(':')[-1]}.pkl")
