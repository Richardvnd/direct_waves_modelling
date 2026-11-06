"""Is there an equally simple direct-wave term that works better than the tied Gaussian? A comparison of envelopes.

Every candidate is one column with one complex amplitude, tied to the trial remnant, with a constant carrier:

    h(s) = A exp[-i a Re(w_220) (s - s0) + E(s) - E(s0)],     s = t / M_f from the strain peak,

and differs only in the log-envelope E(s). x = (s - s_c) / w; s_c and w are constants in M_f units.
  gauss_current  the model in use (dw_term.py): a = 0.91, E = -1.19 gamma_220 s - 0.004 s^2; nothing refitted
  gauss          E = -x^2 / 2                              Gaussian                (a, s_c, w)
  sech           E = -log cosh x                           rise and decay at 1/w   (a, s_c, w)
  sech_kappa     E = -log(e^-x + e^(kappa w x))            rise at 1/w, decay at the horizon's kappa (a, s_c, w)
  lorentz        E = -log(1 + x^2)                         power-law tails         (a, s_c, w)
  damped         E = -b gamma_220 s                        constant damped sinusoid (a, b), cf. the LR term
The constants are calibrated on TRAIN by minimising the mean log10 mismatch (least squares, (2,2) news, prograde
(2,2,n) for n <= 2 at the true remnant, T = 100 M_f, t0 in T0_CAL), Nelder-Mead from several starts. TEST (alternate
runs in spin) is held out. Then for all runs: mismatch at the true remnant against t0 for n <= 0..3, and the remnant
error (grid + Nelder-Mead over (M_f, chi_f), as in 15_mismatch_0305) for n <= 1, 2. Writes results/17_envelopes.pkl.
"""

import itertools
from functools import cache
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

import core
import dw_term

RUNS = ["1449", "2569", "2136", "2145", "2089", "1167", "0305", "2160", "2099", "0178"]     # by chi_f
TRAIN, TEST = RUNS[0::2], RUNS[1::2]
T = 100.0
T0_CAL = (-20.0, -15.0, -10.0, -5.0, 0.0)
N_CAL = 2
T0S = np.arange(-30.0, 30.1, 2.5)
T0S_REMNANT = np.arange(-20.0, 10.1, 5.0)
NS, NS_REMNANT = range(0, 4), (1, 2)
GRID_M, GRID_CHI = np.linspace(-0.15, 0.15, 21), np.linspace(-0.3, 0.3, 21)
STARTS = {"gauss": [(0.9, sc, w) for sc in (-20, -12, -5) for w in (5, 10, 15)],
          "sech": [(0.9, sc, w) for sc in (-15, -8, 0) for w in (3, 6, 12)],
          "sech_kappa": [(0.9, sc, w) for sc in (-15, -8, 0) for w in (3, 6, 12)],
          "lorentz": [(0.9, sc, w) for sc in (-15, -8, 0) for w in (3, 6, 12)],
          "damped": [(a, b) for a in (0.75, 0.9) for b in (0.6, 1.2, 2.0)]}
MODELS = ["none", "gauss_current"] + list(STARTS)


def log_cosh(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2 * ax)) - np.log(2)


def log_env(model, p, s, chif):
    w220 = core.kerr((2, 2, 0, 1), chif)
    if model == "damped":
        return p[1] * w220.imag * s
    x = (s - p[1]) / p[2]
    if model == "gauss":
        return -0.5 * x**2
    if model == "sech":
        return -log_cosh(x)
    if model == "sech_kappa":
        kappa = -core.horizon(chif).imag
        return -np.logaddexp(-x, kappa * p[2] * x)
    if model == "lorentz":
        return -np.log1p(x**2)
    raise ValueError(model)


def column(model, p, tw, t0, Mf, chif):
    """The term on window times tw (simulation units), 1 at t0."""
    if model == "gauss_current":
        return dw_term.column(tw, t0, core.kerr((2, 2, 0, 1), chif), Mf)
    s, s0 = tw / Mf, t0 / Mf
    a = p[0] * core.kerr((2, 2, 0, 1), chif).real
    return np.exp(-1j * a * (s - s0) + log_env(model, p, s, chif) - log_env(model, p, np.array([s0]), chif))


@cache
def run(sim):
    wf = core.load(f"SXS:BBH:{sim}")
    return np.asarray(wf.times), np.asarray(wf[(2, 2)]), wf.Mf, wf.chif


def mismatch(sim, model, p, t0, N, Mf=None, chif=None):
    """Least-squares mismatch with (2,2,n<=N) (+ the term) at remnant (Mf, chif), default the true one; t0 in M_f."""
    t, y, Mf0, chif0 = run(sim)
    Mf, chif = Mf or Mf0, chif or chif0
    if not 0.0 < chif < 0.99:
        return 1.0
    t0 = t0 * Mf0
    tw, yw = core.window(t, y, t0, T * Mf0)
    B = np.exp(-1j * np.outer(tw - t0, [core.kerr((2, 2, n, 1), chif) for n in range(N + 1)]) / Mf)
    if model != "none":
        c = column(model, p, tw, t0, Mf, chif)
        if not np.all(np.isfinite(c)):
            return 1.0
        B = np.column_stack([B, c])
    C = np.linalg.lstsq(B, yw, rcond=None)[0]
    m = B @ C
    return float(1 - np.abs(np.vdot(m, yw)) / np.sqrt(np.vdot(m, m).real * np.vdot(yw, yw).real))


def objective(model, p, sims):
    return np.mean([np.log10(max(mismatch(sim, model, p, t0, N_CAL), 1e-16)) for sim in sims for t0 in T0_CAL])


def calibrate(model):
    best = None
    for x0 in STARTS[model]:
        x0 = np.array(x0, float)
        res = minimize(lambda p: objective(model, p, TRAIN), x0, method="Nelder-Mead",
                       options=dict(initial_simplex=[x0] + [x0 + 0.1 * np.abs(x0) * e + 0.05 * e for e in np.eye(len(x0))],
                                    xatol=1e-4, fatol=1e-5, maxfev=2000))
        if best is None or res.fun < best.fun:
            best = res
    print("calibrated", model, np.round(best.x, 4), f"train {best.fun:.3f}", flush=True)
    return model, best.x


def curves(job):
    model, p, sim = job
    return job[0], sim, {N: np.array([mismatch(sim, model, p, t0, N) for t0 in T0S]) for N in NS}


def remnant(job):
    model, p, sim, N = job
    Mf, chif = run(sim)[2:]
    rows = []
    for t0 in T0S_REMNANT:
        f = lambda q: np.log10(max(mismatch(sim, model, p, t0, N, Mf * (1 + q[0]), chif + q[1]), 1e-16))
        grid = np.array([[f((a, b)) for b in GRID_CHI] for a in GRID_M])
        i, j = np.unravel_index(np.argmin(grid), grid.shape)
        x0 = np.array([GRID_M[i], GRID_CHI[j]])
        r = minimize(f, x0, method="Nelder-Mead", options=dict(
            xatol=1e-6, fatol=1e-6, initial_simplex=[x0, x0 + [0.0075, 0], x0 + [0, 0.015]]))
        rows.append([t0, r.x[0], r.x[1], r.fun])
    return model, sim, N, np.array(rows)


if __name__ == "__main__":
    with Pool(14) as pool:
        params = dict(pool.map(calibrate, list(STARTS)))
        params.update(none=None, gauss_current=None)
        out = dict(runs=RUNS, train=TRAIN, test=TEST, t0=T0S, t0_remnant=T0S_REMNANT, params=params,
                   chif={sim: run(sim)[3] for sim in RUNS}, mm={}, remnant={})
        out["objective"] = {m: dict(train=objective(m, params[m], TRAIN), test=objective(m, params[m], TEST))
                            for m in MODELS}
        for m in MODELS:
            print(f"{m:14s} mean log10 mm (n<=2, t0 = -20..0): train {out['objective'][m]['train']:.3f} "
                  f"test {out['objective'][m]['test']:.3f}", flush=True)
        for model, sim, mm in pool.map(curves, [(m, params[m], s) for m in MODELS for s in RUNS]):
            out["mm"].update({(model, sim, N): v for N, v in mm.items()})
        jobs = [(m, params[m], s, N) for m, s, N in itertools.product(MODELS, RUNS, NS_REMNANT)]
        for model, sim, N, rows in pool.imap_unordered(remnant, jobs):
            out["remnant"][(model, sim, N)] = rows
    core.save(out, "17_envelopes.pkl")
    print("Saved -> results/17_envelopes.pkl")
