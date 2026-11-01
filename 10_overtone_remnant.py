"""Giesler et al. (2019)-style remnant recovery: for each t0 and N, minimise the least-squares mismatch over
(M_f, chi_f) with (2,2,n<=N) on the SXS:BBH:0305 (2,2) strain, without and with the tied Gaussian direct-wave column
(whose frequency and M_f scaling follow the trial remnant; t_peak fixed at the strain peak). Grid, then Nelder-Mead.
Usage: 10_overtone_remnant.py N model  (model: qnm or dw). Writes results/10_overtone_remnant_<model>_N<N>.pkl."""

import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

import core
import dw_term

SIM = "SXS:BBH:0305"
T0S = np.arange(-20.0, 40.01, 1.0)
T = 100.0
N, MODEL = int(sys.argv[1]), sys.argv[2]
GRID_M = np.linspace(-0.3, 0.3, 31)          # relative mass offset
GRID_CHI = np.linspace(0.0, 0.98, 50)

wf = core.load(SIM, kind="strain")
Mf, chif = wf.Mf, wf.chif
t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])

# QNM frequencies on a fine spin grid, splined (qnm's own evaluation is too slow inside the optimiser)
CHI = np.linspace(0.0, 0.99, 400)
W = np.array([[core.kerr((2, 2, n, 1), c) for c in CHI] for n in range(N + 1)])
splines = [(CubicSpline(CHI, w.real), CubicSpline(CHI, w.imag)) for w in W]


def omegas(c):
    return np.array([re(c) + 1j * im(c) for re, im in splines])


def mismatch(tw, yw, t0, M, c):
    if not 0.0 <= c <= 0.99 or M <= 0:
        return 1.0
    w = omegas(c)
    B = np.exp(-1j * np.outer(tw - t0, w) / M)
    if MODEL == "dw":
        B = np.hstack([B, dw_term.column(tw, t0, w[0], M)[:, None]])
    model = B @ np.linalg.lstsq(B, yw, rcond=1e-14)[0]
    return 1 - abs(np.vdot(model, yw)) / np.sqrt(np.vdot(model, model).real * np.vdot(yw, yw).real)


out = dict(sim=SIM, Mf=Mf, chif=chif, t0=T0S, N=N, model=MODEL, M=[], chi=[], mm=[])
for t0 in T0S:
    tw, yw = core.window(t, y, t0 * Mf, T * Mf)
    f = lambda p: np.log10(max(mismatch(tw, yw, t0 * Mf, Mf * (1 + p[0]), p[1]), 1e-16))
    grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
    i, j = np.unravel_index(np.argmin(grid), grid.shape)
    x0 = np.array([GRID_M[i], GRID_CHI[j]])
    res = minimize(f, x0, method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-6, initial_simplex=[x0, x0 + [0.01, 0], x0 + [0, 0.02]]))
    out["M"].append(Mf * (1 + res.x[0])); out["chi"].append(res.x[1]); out["mm"].append(10**res.fun)
    eps = np.hypot(res.x[0], res.x[1] - chif)
    print(MODEL, N, t0, f"dM/M={res.x[0]:+.4f} chi={res.x[1]:.4f} eps={eps:.4f} mm={10**res.fun:.2e}", flush=True)
core.save({k: np.asarray(v) if isinstance(v, list) else v for k, v in out.items()},
          f"10_overtone_remnant_{MODEL}_N{N}.pkl")
