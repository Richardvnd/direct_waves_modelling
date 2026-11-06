"""Recalibrate the tied Gaussian DW for remnant recovery rather than mismatch.

The term keeps the tied form of dw_term.py, with its three constants free:

    h_DW = A exp[-i a Re(w_220) (s - s0) - b gamma_220 (s - s0) - c (s^2 - s0^2) / 2],

current values (a, b, c) = (0.91, 1.19, 0.008). Unlike 17_envelopes' recalibrated Gaussian (constants in M_f units),
the damping stays tied to gamma_220, so the term moves with the trial remnant in the same way as the tied DW.

Objective: the mean over TRAIN runs (as 17_envelopes), start times T0_CAL and QNM contents (2,2,n <= N) for N in NS of
log10(eps + EPS_FLOOR), where eps = |(dM_f / M_f, d chi_f)| of the least-squares remnant fit with the term ((2,2) news,
or strain with the argument "strain"; T = 100 M_f; grid then Nelder-Mead over (M_f, chi_f), as 17_envelopes).
Nelder-Mead over (a, b, c) from several starts, one per process. Then eps on all runs at T0S_EVAL for the tied DW, the
17_envelopes recalibrated Gaussian and the new one (on strain also: the tied DW and the news recalibration converted to
strain, i.e. refitted to the integral of the news term, and the news recalibration as it is).

    19_recalibrate_recovery.py [news | strain]

Writes results/19_recalibrate_recovery[_strain].pkl.
"""

import importlib
import itertools
import sys
from functools import cache
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

import core

env = importlib.import_module("17_envelopes")
KIND = sys.argv[1] if len(sys.argv) > 1 else "news"
SUFFIX = "" if KIND == "news" else "_" + KIND
TRAIN, TEST, RUNS = env.TRAIN, env.TEST, env.RUNS
T = env.T
T0_CAL = (-20.0, -15.0, -10.0, -5.0, 0.0)
NS = (0, 1, 2)
EPS_FLOOR = 1e-4
T0S_EVAL = np.arange(-20.0, 10.1, 5.0)
GRID_M, GRID_CHI = np.linspace(-0.12, 0.12, 11), np.linspace(-0.25, 0.25, 11)
TIED = (0.91, 1.19, 0.008)
# the news calibrations as strain: the same tied form refitted to the integral of the news term (chi_f = 0.68,
# s = -20..30; mismatch ~1e-6)
TIED_H, REC_NEWS, REC_H = (0.8759, 1.2403, 0.00834), (0.93968542, 1.54733725, 0.00631045), (0.9144, 1.5919, 0.00649)
STARTS = ([TIED_H, REC_H] if KIND == "strain" else []) + [
    TIED, (0.937, 1.68, 0.0074), (0.90, 1.00, 0.004), (0.90, 1.50, 0.012), (0.95, 0.80, 0.008),
    (0.85, 1.40, 0.006), (0.93, 1.20, 0.002), (0.88, 2.00, 0.010)]


_CHI = np.linspace(0.0, 0.99, 1999)
_KERR = [CubicSpline(_CHI, [core.kerr((2, 2, n, 1), c) for c in _CHI]) for n in range(max(NS) + 1)]


@cache
def run(sim):
    wf = core.load(f"SXS:BBH:{sim}", kind=KIND)
    return np.asarray(wf.times), np.asarray(wf[(2, 2)]), wf.Mf, wf.chif


def kerr(n, chif):
    """M_f omega_22n from a spline table (core.kerr calls qnm, which dominates the cost of a fit)."""
    return complex(_KERR[n](chif))


def column(p, tw, t0, Mf, chif):
    """The tied term with constants p = (a, b, c) on window times tw (simulation units), 1 at t0."""
    w = kerr(0, chif)
    a, b, c = p
    s, s0 = tw / Mf, t0 / Mf
    return np.exp(-1j * a * w.real * (s - s0) + b * w.imag * (s - s0) - 0.5 * c * (s**2 - s0**2))


def mismatch(sim, model, p, t0, N, Mf, chif):
    """As 17_envelopes.mismatch, for model "tied" (constants p) or any 17_envelopes model; t0 in M_f."""
    t, y, Mf0, _ = run(sim)
    if not 0.0 < chif < 0.99:
        return 1.0
    t0 = t0 * Mf0
    tw, yw = core.window(t, y, t0, T * Mf0)
    B = np.exp(-1j * np.outer(tw - t0, [kerr(n, chif) for n in range(N + 1)]) / Mf)
    c = column(p, tw, t0, Mf, chif) if model == "tied" else env.column(model, p, tw, t0, Mf, chif)
    if not np.all(np.isfinite(c)):
        return 1.0
    B = np.column_stack([B, c])
    C = np.linalg.lstsq(B, yw, rcond=None)[0]
    m = B @ C
    return float(1 - np.abs(np.vdot(m, yw)) / np.sqrt(np.vdot(m, m).real * np.vdot(yw, yw).real))


def remnant_eps(sim, model, p, t0, N):
    Mf, chif = run(sim)[2:]
    f = lambda q: np.log10(max(mismatch(sim, model, p, t0, N, Mf * (1 + q[0]), chif + q[1]), 1e-16))
    grid = np.array([[f((x, y)) for y in GRID_CHI] for x in GRID_M])
    i, j = np.unravel_index(np.argmin(grid), grid.shape)
    x0 = np.array([GRID_M[i], GRID_CHI[j]])
    r = minimize(f, x0, method="Nelder-Mead",
                 options=dict(xatol=1e-6, fatol=1e-6, initial_simplex=[x0, x0 + [0.012, 0], x0 + [0, 0.025]]))
    return float(np.hypot(*r.x))


def objective(p, sims=TRAIN):
    if not (0.5 < p[0] < 1.2 and -1.0 < p[1] < 5.0 and 0.0 <= p[2] < 0.05):
        return 10.0
    return float(np.mean([np.log10(remnant_eps(s, "tied", p, t0, N) + EPS_FLOOR)
                          for s in sims for t0 in T0_CAL for N in NS]))


def calibrate(x0):
    x0 = np.array(x0, float)
    simplex = [x0] + [x0 + np.array(d) for d in ((0.03, 0, 0), (0, 0.2, 0), (0, 0, 0.002))]
    res = minimize(objective, x0, method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, xatol=1e-4, fatol=2e-3, maxfev=400))
    print("start", np.round(x0, 4), "->", np.round(res.x, 4), f"objective {res.fun:.4f} ({res.nfev} evals)", flush=True)
    return res.x, res.fun


def evaluate(job):
    name, model, p, sim, N = job
    return name, sim, N, np.array([remnant_eps(sim, model, p, t0, N) for t0 in T0S_EVAL])


if __name__ == "__main__":
    with Pool(len(STARTS)) as pool:
        fits = pool.map(calibrate, STARTS)
    best, fun = min(fits, key=lambda x: x[1])
    print("best", np.round(best, 5), f"objective {fun:.4f}; tied {objective(TIED):.4f}"
          + (f", tied as strain {objective(TIED_H):.4f}, news rec {objective(REC_NEWS):.4f}, news rec as strain "
             f"{objective(REC_H):.4f}" if KIND == "strain" else ""), flush=True)
    cal20 = core.read("17_envelopes.pkl")["params"]["gauss"]
    variants = {"tied": ("tied", TIED), "cal20": ("gauss", cal20), "rec": ("tied", tuple(best))}
    if KIND == "strain":
        variants.update(tied_h=("tied", TIED_H), rec_news=("tied", REC_NEWS), rec_h=("tied", REC_H))
    jobs = [(name, m, p, s, N) for name, (m, p) in variants.items() for s in RUNS for N in NS]
    with Pool(14) as pool:
        eps = {(n, s, N): e for n, s, N, e in pool.map(evaluate, jobs)}
    out = dict(best=best, objective=fun, fits=fits, starts=STARTS, variants=variants, eps=eps, t0=T0S_EVAL,
               train=TRAIN, test=TEST, objective_test={n: objective(p, TEST) if m == "tied" else None
                                                       for n, (m, p) in variants.items()})
    core.save(out, f"19_recalibrate_recovery{SUFFIX}.pkl")
    print(f"Saved -> results/19_recalibrate_recovery{SUFFIX}.pkl")
