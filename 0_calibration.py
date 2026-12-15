"""Calibrate the PP^(1) constants (alpha, beta, gamma) on the (2,2) news and strain of the 114 non-precessing SXS runs
of arXiv:2610.25176, minimising the spin-weighted mean log residual of QNM + PP^(1) fits over T = 100 M_f windows.
--per-run also fits each run alone, for 3_corner.py. Writes results/0_calibration.json and 0_calibration_fits_*.npz."""

from core import load_cce   # first: one thread per worker

import json
import os
import sys
from multiprocessing import Pool

import bayrnr
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, norm

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_FILE = os.path.join(HERE, "simulations.txt")   # the aligned-spin runs of arXiv:2610.25176
DATA = os.path.join(HERE, "results", "0_calibration_data_{}.npz")
OUT = os.path.join(HERE, "results", "0_calibration.json")
FITS = os.path.join(HERE, "results", "0_calibration_fits_{}.npz")
KINDS = ("news", "strain")
QNMS = [(2, 2, 0, 1), (2, 2, 1, 1), (2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]   # (l, m, n, p); p = -1 is the mirror
T0S = (-15.0, -10.0, -5.0, 0.0)   # window starts, M_f from the (2,2) strain peak
T = 100.0                         # window length, M_f
S_RANGE = (-25.0, 120.0)          # s cached per run
SPIN_MEAN, SPIN_WIDTH = 0.69, 0.1
START = {"news": (0.8989, 0.6959, 0.00676), "strain": (0.8690, 0.7318, 0.00747)}   # Nelder-Mead starts
WORKERS = 8


def simulations():
    return open(SIM_FILE).read().split()


def peak_time(t, y):
    """Time of max |y|, refined by a parabola through the three samples around it."""
    i = int(np.argmax(np.abs(y)))
    a = np.abs(y[i - 1:i + 2])
    return t[i] + 0.5 * (a[0] - a[2]) / (a[0] - 2 * a[1] + a[2]) * (t[1] - t[0])


def load(job):
    """(s, (2,2) data, chi_f) of one run, s = t / M_f from the (2,2) strain peak, cut to S_RANGE."""
    run, kind = job
    get = lambda k: load_cce(run.split(":")[-1], k) if "ExtCCE" in run else bayrnr.load_sxs(run, kind=k, download=False)
    h = get("strain")
    s_h = h.times / h.Mf
    near = np.abs(s_h) < 60
    s_peak = peak_time(s_h[near], np.asarray(h[(2, 2)])[near])
    wf = h if kind == "strain" else get(kind)
    s = wf.times / wf.Mf - s_peak
    keep = (s >= S_RANGE[0]) & (s < S_RANGE[1])
    return s[keep], np.asarray(wf[(2, 2)])[keep], h.chif


def load_all(kind, runs):
    path = DATA.format(kind)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        assert list(z["runs"]) == runs, "simulation list changed: delete " + path
        return list(zip(z["s"], z["y"], z["chif"]))
    with Pool(WORKERS) as pool:
        data = pool.map(load, [(r, kind) for r in runs])
    np.savez(path, runs=runs, s=np.array([d[0] for d in data], dtype=object),
             y=np.array([d[1] for d in data], dtype=object), chif=[d[2] for d in data])
    return data


def residual_fraction(s, y, chif, s0, gdw=None):
    """|y - fit|^2 / |y|^2 over [s0, s0 + T) for the least-squares fit of QNMS and, unless gdw is None, PP^(1)."""
    w = (s >= s0) & (s < s0 + T)
    s, y = s[w], y[w]
    X = np.exp(-1j * np.outer(s - s0, [bayrnr.kerr.omega(*q, chif) for q in QNMS]))
    if gdw is not None:
        a, b, g = gdw
        ref = bayrnr.kerr.omega_light_ring(2, chif)
        pp = np.exp(-1j * (a * ref.real + 1j * b * ref.imag) * (s - s0) - 0.5 * g * (s**2 - s0**2))
        X = np.column_stack([X, pp])
    amps = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.sum(np.abs(y - X @ amps) ** 2) / np.sum(np.abs(y) ** 2)


def run_cost(d, gdw, t0s=T0S):
    """Mean log residual fraction of one run over the windows starting at t0s."""
    s, y, c = d
    return float(np.mean([np.log(residual_fraction(s, y, c, s0, gdw)) for s0 in t0s]))


def spin_weights(chi):
    """p(chi) / p_catalog(chi) at each run's spin (p Gaussian, p_catalog a KDE of the catalog), with mean 1."""
    w = norm.pdf(chi, SPIN_MEAN, SPIN_WIDTH) / gaussian_kde(chi)(chi)
    return w / w.mean()


_W = {}


def _init(data):
    _W["data"] = data


def _cost_of_run(args):
    i, gdw = args
    return run_cost(_W["data"][i], gdw)


def calibrate(data, weights, start):
    """Global constants: Nelder-Mead on the weighted mean cost, each evaluation spread over the runs."""
    with Pool(WORKERS, initializer=_init, initargs=(data,)) as pool:
        def f(x):
            costs = pool.map(_cost_of_run, [(i, None if x is None else tuple(x)) for i in range(len(data))])
            return float(np.sum(weights * costs) / weights.sum())

        res = minimize(f, start, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
        qnm_only = f(None)
    return dict(consts=[float(v) for v in res.x], residual=float(np.exp(res.fun)),
                residual_qnm_only=float(np.exp(qnm_only)), evaluations=int(res.nfev))


def fit_one(job):
    """One run's constants on the given windows (Nelder-Mead from the global value)."""
    d, t0s, start = job
    res = minimize(lambda x: run_cost(d, tuple(x), t0s), start, method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
    return [float(v) for v in res.x], float(np.exp(res.fun))


if __name__ == "__main__":
    runs = simulations()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for kind in KINDS:
        data = load_all(kind, runs)
        chi = np.array([d[2] for d in data], float)
        w = spin_weights(chi)
        print(f"{kind}: {len(data)} runs, chi_f {chi.min():.3f} to {chi.max():.3f}; "
              f"effective number of runs {w.sum() ** 2 / np.sum(w ** 2):.1f}", flush=True)
        res = out.setdefault(kind, {})
        for name, weights in (("unweighted", np.ones_like(w)), ("weighted", w)):
            if name not in res:
                res[name] = calibrate(data, weights, START[kind])
                res["n_eff"] = float(w.sum() ** 2 / np.sum(w ** 2))
                with open(OUT, "w") as f:
                    json.dump(out, f, indent=1)
            r = res[name]
            a, b, g = r["consts"]
            print(f"  {name:10s}: (alpha, beta, gamma) = ({a:.4f}, {b:.4f}, {g:.5f}); geometric-mean residual "
                  f"{r['residual_qnm_only']:.2e} (QNMs only) -> {r['residual']:.2e}", flush=True)

        if "--per-run" in sys.argv:
            g = tuple(res["weighted"]["consts"])
            jobs = [(d, (t0,), g) for d in data for t0 in T0S] + [(d, T0S, g) for d in data]
            with Pool(WORKERS) as pool:
                fits = pool.map(fit_one, jobs, chunksize=4)
            params, costs = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
            n, k = len(data), len(T0S)
            np.savez(FITS.format(kind), runs=runs, chif=chi, t0=list(T0S), T=T, weights=w,
                     per_window=params[:n * k].reshape(n, k, 3), per_window_residual=costs[:n * k].reshape(n, k),
                     per_run=params[n * k:], per_run_residual=costs[n * k:],
                     global_fit=res["weighted"]["consts"], global_fit_unweighted=res["unweighted"]["consts"])
            print(f"  per-run fits -> {FITS.format(kind)}", flush=True)
