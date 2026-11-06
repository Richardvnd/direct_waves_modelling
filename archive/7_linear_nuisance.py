"""Extra terms with no free nonlinear parameters: everything fixed by the trial (M_f, chi_f), amplitudes linear.

As 7_nuisance_remnant (least squares, (2,2) news, prograde (2,2,n <= N), T = 100 M_f, mismatch minimised over
(M_f, chi_f)), with extra linear columns
  G1-tied   one Gaussian-envelope term exp(-i w_p s - GDOT s^2 / 2), w_p = 0.91 Re w_220 - 0.55 i lambda (the 7_term_models
            calibration), s in trial-M_f units from the strain peak
  SVD-r     the top r left singular vectors (over the window) of the Gaussian-envelope family with Re w_p / Re w_220 in
            [0.75, 1.1] and -Im w_p / lambda in [0, 1.2], r = 1, 2, 3
The SVD basis is recomputed at each trial remnant, so the model is a fixed linear subspace for each (M_f, chi_f).
Writes results/7_linear_nuisance_<sim>.pkl.
"""

import os
import sys

import numpy as np
from scipy.optimize import minimize

import core

SIMS = sys.argv[1:]
T0S = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 10.0, 14.0]
T = 100.0
NS = (1, 2, 3)
GDOT = 0.008
A_RE, A_IM = 0.91, 0.55
FAMILY = np.array([(a, b) for a in np.linspace(0.75, 1.1, 15) for b in np.linspace(0.0, 1.2, 13)])
GRID_M = np.linspace(-0.12, 0.12, 25)
GRID_CHI = np.linspace(-0.25, 0.25, 25)
MODELS = tuple(os.environ.get("DW_MODELS", "G1-tied,SVD-1,SVD-2,SVD-3").split(","))
TAG = os.environ.get("DW_TAG", "")


def gaussian(s, s0, w):
    return np.exp(-1j * np.outer(s - s0, w) - 0.5 * GDOT * (s**2 - s0**2)[:, None])


def extra_columns(name, tw, t0, M, chif):
    """t0 (window start) in simulation units; s and s0 in trial-M_f units from the strain peak."""
    s, s0 = tw / M, t0 / M
    re220 = core.kerr((2, 2, 0, 1), chif).real
    lam = -core.light_ring(chif).imag
    if name == "G1-tied":
        return gaussian(s, s0, np.array([A_RE * re220 - 1j * A_IM * lam]))
    if name == "G1-LR":     # the light-ring line of arXiv:2610.25176 Fig. 1 as w_p (the filtered tracks at the peak)
        return gaussian(s, s0, np.array([core.dw_lr(chif)]))
    U, sv, _ = np.linalg.svd(gaussian(s, s0, FAMILY[:, 0] * re220 - 1j * FAMILY[:, 1] * lam), full_matrices=False)
    return U[:, :int(name.split("-")[1])]


def mismatch(tw, yw, t0, N, M, chif, name):
    if not 0.0 < chif < 0.99:
        return 1.0
    w = np.array([core.kerr((2, 2, n, 1), chif) for n in range(N + 1)])
    B = np.exp(-1j * np.outer(tw - t0, w) / M)
    if name != "none":
        B = np.hstack([B, extra_columns(name, tw, t0, M, chif)])
    C = np.linalg.lstsq(B, yw, rcond=1e-12)[0]
    model = B @ C
    return float(1 - np.abs(np.vdot(model, yw)) / np.sqrt(np.vdot(model, model).real * np.vdot(yw, yw).real))


for sim in SIMS:
    wf = core.load(sim)
    Mf, chif = wf.Mf, wf.chif
    t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])
    out = dict(sim=sim, Mf=Mf, chif=chif, t0=np.array(T0S), remnant={})
    for t0 in T0S:
        tw, yw = core.window(t, y, t0 * Mf, T * Mf)
        for name in MODELS:
            for N in NS:
                f = lambda p: np.log10(max(mismatch(tw, yw, t0 * Mf, N, Mf * (1 + p[0]), chif + p[1], name), 1e-16))
                grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
                i, j = np.unravel_index(np.argmin(grid), grid.shape)
                x0 = np.array([GRID_M[i], GRID_CHI[j]])
                res = minimize(f, x0, method="Nelder-Mead",
                               options=dict(xatol=1e-5, fatol=1e-5, initial_simplex=[x0, x0 + [0.005, 0], x0 + [0, 0.01]]))
                out["remnant"][(name, N, t0)] = dict(dM=res.x[0], dchi=res.x[1], log_mm=res.fun,
                                                     eps=float(np.hypot(*res.x)))
                print(sim, t0, name, N, f"eps={np.hypot(*res.x):.4f} mm=1e{res.fun:.2f}", flush=True)
    core.save(out, f"7_linear_nuisance{TAG}_{sim.split(':')[-1]}.pkl")
