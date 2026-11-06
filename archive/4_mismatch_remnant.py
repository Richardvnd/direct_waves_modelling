"""Mismatch curves and remnant (M_f, chi_f) recovery with and without the light-ring direct-wave term.

(2,2) news, least squares, prograde (2,2,n) for n <= N, optionally plus a damped term whose frequency follows
0.73 m Omega_LR - 0.68 i lambda of the trial spin (arXiv:2610.25176), T = 100 M_f. For the remnant, the mismatch is
minimised over (M_f, chi_f) (coarse grid, then Nelder-Mead), and the error is
eps = sqrt((dM/M)^2 + (dchi)^2). Writes results/4_mismatch_remnant_<sim>.pkl.
"""

import sys

import numpy as np
from scipy.optimize import minimize

import core

SIMS = sys.argv[1:] or ["SXS:BBH_ExtCCE:0001", "SXS:BBH_ExtCCE:0004", "SXS:BBH_ExtCCE:0010", "SXS:BBH:0305",
                        "SXS:BBH:2483", "SXS:BBH:0201"]
T0S = np.arange(-10.0, 30.1, 1.0)          # M_f after the strain peak
T0S_REMNANT = np.arange(-10.0, 30.1, 2.0)
T = 100.0
NS = range(0, 8)
DW_MODELS = {"none": None, "LR": core.dw_lr, "horizon": core.horizon}
GRID_M = np.linspace(-0.12, 0.12, 41)     # relative mass offsets
GRID_CHI = np.linspace(-0.25, 0.25, 41)   # spin offsets


def omegas(N, dw, chif):
    w = [core.kerr((2, 2, n, 1), chif) for n in range(N + 1)]
    return w + ([dw(chif)] if dw is not None else [])


def mismatch(t, y, N, dw, t0, Mf, chif):
    if not 0.0 < chif < 0.99:
        return 1.0
    return core.ls_fit(t, y, omegas(N, dw, chif), t0, T, Mf)[1]


for sim in SIMS:
    wf = core.load(sim)
    Mf, chif = wf.Mf, wf.chif
    t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])
    out = dict(sim=sim, Mf=Mf, chif=chif, t0=T0S, t0_remnant=T0S_REMNANT, mm={}, remnant={})
    for name, dw in DW_MODELS.items():
        for N in NS:
            out["mm"][(name, N)] = np.array([mismatch(t, y, N, dw, t0 * Mf, Mf, chif) for t0 in T0S])
    for name in ("none", "LR"):
        dw = DW_MODELS[name]
        for N in (1, 2, 3, 5, 7):
            rows = []
            for t0 in T0S_REMNANT:
                f = lambda p: np.log10(max(mismatch(t, y, N, dw, t0 * Mf, Mf * (1 + p[0]), chif + p[1]), 1e-16))
                grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
                i, j = np.unravel_index(np.argmin(grid), grid.shape)
                res = minimize(f, [GRID_M[i], GRID_CHI[j]], method="Nelder-Mead",
                               options=dict(xatol=1e-6, fatol=1e-6, initial_simplex=[[GRID_M[i], GRID_CHI[j]],
                                            [GRID_M[i] + 0.006, GRID_CHI[j]], [GRID_M[i], GRID_CHI[j] + 0.0125]]))
                rows.append([t0, res.x[0], res.x[1], res.fun])
            out["remnant"][(name, N)] = np.array(rows)
            print(sim, name, N, flush=True)
    core.save(out, f"4_mismatch_remnant_{sim.split(':')[-1]}.pkl")
