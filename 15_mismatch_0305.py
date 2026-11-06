"""Mismatch and remnant recovery for SXS:BBH:0305 from t0 = -30 to 30 M_f: overtones, the light-ring term and the DW.

As 4_mismatch_remnant ((2,2) news, least squares, prograde (2,2,n) for n <= N, T = 100 M_f; the remnant minimises the
mismatch over (M_f, chi_f), coarse grid then Nelder-Mead, eps = sqrt((dM/M)^2 + dchi^2)), for N = 0..4 and three extra
terms, each tied to the trial remnant with one complex amplitude:
  none  QNMs only
  LR    a damped sinusoid at 0.73 m Omega_LR - 0.68 i lambda (arXiv:2610.25176, Fig. 1), constant in time
  DW    the tied Gaussian of dw_term.py, anchored to the (2,2,0) QNM: w_p = 0.91 Re w_220 - 1.19 i gamma_220
  DW_LR the same Gaussian anchored to the light ring instead: w_p = 0.87 m Omega_LR - 0.55 i lambda (the spin averages
        of the DW coefficients, which they match to 1.3% and 3% for chi_f <= 0.95)
Also stores the fits at the true remnant for the waveform figure. Each (term, N) runs in its own process.

    15_mismatch_0305.py [TERM ...]    (default all; updates results/15_mismatch_0305.pkl in place)
"""

import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

import core
import dw_term

SIM = "SXS:BBH:0305"
T0S = np.arange(-30.0, 30.1, 1.0)          # M_f after the strain peak
T0S_REMNANT = np.arange(-30.0, 30.1, 2.0)
T = 100.0
NS = range(0, 5)
TERMS = ("none", "LR", "DW", "DW_LR")
LR_RE, LR_IM = 0.87, 0.55                   # DW_LR: w_p = LR_RE m Omega_LR - LR_IM i lambda
GRID_M = np.linspace(-0.15, 0.15, 41)      # relative mass offsets
GRID_CHI = np.linspace(-0.3, 0.3, 41)      # spin offsets
SHOW = dict(t0=(-20.0, -10.0, 0.0, 10.0), N=(2,))


def columns(tw, t0, N, term, Mf, chif):
    """QNM columns (and the extra term's) at the trial remnant, each 1 at the window start; t in simulation units."""
    w = [core.kerr((2, 2, n, 1), chif) for n in range(N + 1)]
    if term == "LR":
        w.append(core.dw_lr(chif))
    B = np.exp(-1j * np.outer(tw - t0, w) / Mf)
    if term == "DW":
        B = np.column_stack([B, dw_term.column(tw, t0, core.kerr((2, 2, 0, 1), chif), Mf)])
    if term == "DW_LR":
        lr = core.light_ring(chif)
        wp = LR_RE * lr.real + 1j * LR_IM * lr.imag
        s, s0 = tw / Mf, t0 / Mf
        B = np.column_stack([B, np.exp(-1j * wp * (s - s0) - 0.5 * dw_term.GDOT * (s**2 - s0**2))])
    return B


def fit(t, y, t0, N, term, Mf, chif):
    tw, yw = core.window(t, y, t0, T * Mf)
    B = columns(tw, t0, N, term, Mf, chif)
    C = np.linalg.lstsq(B, yw, rcond=None)[0]
    model = B @ C
    mm = 1 - np.abs(np.vdot(model, yw)) / np.sqrt(np.vdot(model, model).real * np.vdot(yw, yw).real)
    return C, float(mm)


def mismatch(t, y, t0, N, term, Mf, chif):
    if not 0.0 < chif < 0.99:
        return 1.0
    return fit(t, y, t0, N, term, Mf, chif)[1]


wf = core.load(SIM)
Mf, chif = wf.Mf, wf.chif
t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])


def scan(job):
    term, N = job
    mm = np.array([mismatch(t, y, t0 * Mf, N, term, Mf, chif) for t0 in T0S])
    rows = []
    for t0 in T0S_REMNANT:
        f = lambda p: np.log10(max(mismatch(t, y, t0 * Mf, N, term, Mf * (1 + p[0]), chif + p[1]), 1e-16))
        grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
        i, j = np.unravel_index(np.argmin(grid), grid.shape)
        x0 = np.array([GRID_M[i], GRID_CHI[j]])
        res = minimize(f, x0, method="Nelder-Mead", options=dict(
            xatol=1e-6, fatol=1e-6, initial_simplex=[x0, x0 + [0.0075, 0], x0 + [0, 0.015]]))
        rows.append([t0, res.x[0], res.x[1], res.fun])
    print(SIM, term, N, flush=True)
    return mm, np.array(rows)


if __name__ == "__main__":
    terms = sys.argv[1:] or TERMS
    try:
        out = core.read("15_mismatch_0305.pkl")
    except FileNotFoundError:
        out = dict(sim=SIM, Mf=Mf, chif=chif, t0=T0S, t0_remnant=T0S_REMNANT, mm={}, remnant={}, fits={})
    jobs = [(term, N) for term in terms for N in NS]
    with Pool(len(jobs)) as pool:
        for job, (mm, rows) in zip(jobs, pool.map(scan, jobs)):
            out["mm"][job], out["remnant"][job] = mm, rows
    for term in terms:
        for N in SHOW["N"]:
            for t0 in SHOW["t0"]:
                C, mm = fit(t, y, t0 * Mf, N, term, Mf, chif)
                out["fits"][(term, N, t0)] = dict(C=C, mm=mm)
    out["t"], out["y"] = t, y
    core.save(out, "15_mismatch_0305.pkl")
    print("Saved -> results/15_mismatch_0305.pkl")
