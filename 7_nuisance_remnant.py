"""Remnant recovery with the extra term as a nuisance: does a better-shaped term stop it biasing M_f and chi_f?

As 4_mismatch_remnant (least squares on the (2,2) news, prograde (2,2,n <= N), T = 100 M_f, mismatch minimised over
(M_f, chi_f)), with the extra term
  none     no extra term
  D-LR     damped, frequency 0.73 m Omega_LR - 0.68 i lambda of the trial spin
  D-free   damped, frequency free (profiled over a grid at each trial remnant)
  G1-free  Gaussian envelope, w(s) = w_p - i GDOT s with GDOT fixed, w_p free (profiled)
The free terms are profiled with variable projection: at each trial remnant the QNM columns are projected out once and
every grid column is scored at once. Writes results/7_nuisance_remnant_<sim>.pkl.
"""

import sys

import numpy as np
from scipy.optimize import minimize

import core

SIMS = sys.argv[1:]
T0S = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 10.0, 14.0]
T = 100.0
NS = (1, 2, 3)
GDOT = 0.008
GRID_M = np.linspace(-0.12, 0.12, 25)
GRID_CHI = np.linspace(-0.25, 0.25, 25)
WP = core.frequency_grid(re=(0.2, 1.1), im=(-0.05, 0.6), n=(73, 53))[0]
MODELS = ("none", "D-LR", "D-free", "G1-free")


def columns(s, s0, wp, gdot):
    """exp(-i w_p (s - s0) - gdot (s^2 - s0^2) / 2) for each row of wp; s in M_f from the peak."""
    w = wp[:, 0] - 1j * wp[:, 1]
    return np.exp(-1j * np.outer(s - s0, w) - 0.5 * gdot * (s**2 - s0**2)[:, None])


def mismatch(tw, yw, t0, N, Mf, chif, extra):
    """Least-squares mismatch with prograde (2,2,n <= N) at (Mf, chif) plus the best of the columns `extra`."""
    if not 0.0 < chif < 0.99:
        return 1.0
    w = np.array([core.kerr((2, 2, n, 1), chif) for n in range(N + 1)])
    B = np.exp(-1j * np.outer(tw - t0, w) / Mf)
    Q, _ = np.linalg.qr(B)
    fit = Q @ (Q.conj().T @ yw)
    r = yw - fit
    yy = np.vdot(yw, yw).real
    ff = np.vdot(fit, fit).real
    fy = np.vdot(fit, yw)
    if extra is None:
        return 1 - abs(fy) / np.sqrt(ff * yy)
    # With up = u - Q Q^H u and r orthogonal to Q: |up|^2 = |u|^2 - |Q^H u|^2, up^H r = u^H r and
    # up^H y = u^H y - (Q^H u)^H (Q^H y), so the projected columns are never formed.
    U, unorm2 = extra(Mf, chif)
    QU = Q.conj().T @ U
    uu = unorm2 - np.einsum("ij,ij->j", QU.conj(), QU).real
    ok = uu > 1e-10 * unorm2
    c = np.where(ok, (U.conj().T @ r) / np.where(ok, uu, 1.0), 0.0)
    norm2 = ff + np.abs(c) ** 2 * uu
    over = fy + np.conj(c) * (U.conj().T @ yw - QU.conj().T @ (Q.conj().T @ yw))
    return float(np.min(1 - np.abs(over) / np.sqrt(norm2 * yy)))


for sim in SIMS:
    wf = core.load(sim)
    Mf, chif = wf.Mf, wf.chif
    t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])
    out = dict(sim=sim, Mf=Mf, chif=chif, t0=np.array(T0S), remnant={})
    for t0 in T0S:
        tw, yw = core.window(t, y, t0 * Mf, T * Mf)
        s, s0 = tw / Mf, t0
        U_D, U_G = columns(s, s0, WP, 0.0), columns(s, s0, WP, GDOT)
        lr_column = lambda M, c: np.exp(-1j * (tw - t0 * Mf) * core.dw_lr(c) / M)[:, None]
        n_D, n_G = np.sum(np.abs(U_D) ** 2, axis=0), np.sum(np.abs(U_G) ** 2, axis=0)
        extras = {
            "none": None,
            "D-LR": lambda M, c: (lr_column(M, c), np.sum(np.abs(lr_column(M, c)) ** 2, axis=0)),
            "D-free": lambda M, c: (U_D, n_D),
            "G1-free": lambda M, c: (U_G, n_G),
        }
        for name in MODELS:
            for N in NS:
                f = lambda p: np.log10(max(mismatch(tw, yw, t0 * Mf, N, Mf * (1 + p[0]), chif + p[1], extras[name]),
                                           1e-16))
                grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
                i, j = np.unravel_index(np.argmin(grid), grid.shape)
                x0 = np.array([GRID_M[i], GRID_CHI[j]])
                res = minimize(f, x0, method="Nelder-Mead",
                               options=dict(xatol=1e-5, fatol=1e-5, initial_simplex=[x0, x0 + [0.005, 0], x0 + [0, 0.01]]))
                out["remnant"][(name, N, t0)] = dict(dM=res.x[0], dchi=res.x[1], log_mm=res.fun,
                                                     eps=float(np.hypot(*res.x)))
                print(sim, t0, name, N, f"eps={np.hypot(*res.x):.4f} mm=1e{res.fun:.2f}", flush=True)
    core.save(out, f"7_nuisance_remnant_{sim.split(':')[-1]}.pkl")
