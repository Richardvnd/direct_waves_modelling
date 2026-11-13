"""Calibrate the Gaussian direct wave (alpha, beta, gamma) by least squares on the (2,2) strain of the 114 non-precessing
runs of arXiv:2610.25176; writes results/1_calibration.json."""

# GDW: exp(-i omega_p s - gamma s^2 / 2), omega_p = alpha m Omega_LR - i beta lambda (prograde light ring), s = (t - t_peak) / M_f.
# Each run and start time is fitted by least squares with five QNMs plus the GDW, and the mean log residual fraction is
# minimised; gamma = 0 is the paper's LRDW. The constants are also fitted on each half of the run list as a check.

import importlib.util
import json
import os
from multiprocessing import Pool

import bayrnr
import numpy as np
from scipy.optimize import minimize

from core import load_cce

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_FILE = os.path.join(os.path.dirname(HERE), "direct_waves_LR", "simulations.py")
CACHE = os.path.join(HERE, "results", "1_calibration_data.npz")
T0S = [-15.0, -10.0, -5.0, 0.0]   # window starts, M_f from the strain peak (up to the peak: the PP and (2,2,1) are degenerate after it)
S_RANGE = (-20.0, 35.0)   # s cached per run, wide enough for other window sets
T = 15.0                 # window length, M_f
QNMS = [(2, 2, 0, 1), (2, 2, 1, 1), (2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]   # (l, m, n, p); p = -1 is the mirror
START = (0.8541, 0.7457, 0.00697)   # the earlier calibration (t0 = -5, 0, 5); now (0.8584, 0.7328, 0.00778)
REFERENCES = {   # (base, constants) for comparison
    "LRDW (paper, gamma = 0)": ("LR", (0.7283, 0.6842, 0.0)),
    "previous GDWstrain (220-based)": ("220", (0.891, 1.627, 0.0071)),
}


def simulations():
    spec = importlib.util.spec_from_file_location("simulations", SIM_FILE)
    sims = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sims)
    return [r["id"] for r in sims.read_sims() if r["batch"] != "antialigned" and r["type"] != "precessing"]


def load(run):
    """s = t / M_f from the strain peak, the (2,2) strain and chi_f, cut to the calibration windows."""
    wf = load_cce(run.split(":")[-1], "strain") if "ExtCCE" in run else bayrnr.load_sxs(run, kind="strain", download=False)
    s = wf.times / wf.Mf
    keep = (s >= S_RANGE[0]) & (s < S_RANGE[1])
    return s[keep], np.asarray(wf[(2, 2)])[keep], wf.chif


def residual_fraction(s, y, chif, s0, gdw=None, base="LR"):
    """|y - fit|^2 / |y|^2 over [s0, s0 + T), with an optional GDW column of constants `gdw` = (alpha, beta, gamma).

    base = "220" gives the previous GDW, whose peak frequency is built on the 220 QNM instead of the light ring.
    """
    w = (s >= s0) & (s < s0 + T)
    s, y = s[w], y[w]
    X = np.exp(-1j * np.outer(s - s0, [bayrnr.kerr.omega(*q, chif) for q in QNMS]))
    if gdw is not None:
        a, b, g = gdw
        ref = bayrnr.kerr.omega_light_ring(2, chif) if base == "LR" else bayrnr.kerr.omega(2, 2, 0, 1, chif)
        w_p = a * ref.real + 1j * b * ref.imag
        X = np.column_stack([X, np.exp(-1j * w_p * (s - s0) - 0.5 * g * (s**2 - s0**2))])
    amps = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.sum(np.abs(y - X @ amps) ** 2) / np.sum(np.abs(y) ** 2)


def cost(gdw, data, base="LR", t0s=T0S):
    return np.mean([np.log(residual_fraction(s, y, c, s0, gdw, base)) for s, y, c in data for s0 in t0s])


def calibrate(data, t0s=T0S):
    res = minimize(cost, START, args=(data, "LR", t0s), method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
    return tuple(float(v) for v in res.x), float(res.fun)


if __name__ == "__main__":
    runs = simulations()
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        assert list(z["runs"]) == runs, "simulation list changed: delete " + CACHE
        assert min(s[0] for s in z["s"]) <= S_RANGE[0] + 0.5 and max(s[-1] for s in z["s"]) >= S_RANGE[1] - 0.5, \
            "cached s range too short: delete " + CACHE
        data = list(zip(z["s"], z["y"], z["chif"]))
    else:
        with Pool(16) as pool:
            data = pool.map(load, runs)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez(CACHE, runs=runs, s=np.array([d[0] for d in data], dtype=object),
                 y=np.array([d[1] for d in data], dtype=object), chif=[d[2] for d in data])
    print(f"{len(data)} runs, chi_f {min(d[2] for d in data):.3f} to {max(d[2] for d in data):.3f}")

    with Pool(3) as pool:
        (best, f_best), (even, _), (odd, _) = pool.map(calibrate, [data, data[0::2], data[1::2]])

    fmt = "({:.4f}, {:.4f}, {:.5f})".format
    print("strain, geometric mean residual fraction")
    print(f"{'QNMs only':>32} : {np.exp(cost(None, data)):.3e}")
    for name, (base, c) in REFERENCES.items():
        print(f"{name:>32} : {np.exp(cost(c, data, base)):.3e}  {fmt(*c)}")
    print(f"{'GDW (light ring), calibrated':>32} : {np.exp(f_best):.3e}  (alpha, beta, gamma) = {fmt(*best)}")
    print(f"{'even half':>32} : {fmt(*even)}")
    print(f"{'odd half':>32} : {fmt(*odd)}")

    per_run = {run: {"chif": float(c), "qnm": [residual_fraction(s, y, c, s0) for s0 in T0S],
                     "gdw": [residual_fraction(s, y, c, s0, best) for s0 in T0S]}
               for run, (s, y, c) in zip(runs, data)}  # fmt: skip
    worse = [r for r, v in per_run.items() if np.mean(np.log(v["gdw"])) > np.mean(np.log(v["qnm"])) - np.log(2)]
    print(f"runs where the GDW improves the residual by less than a factor 2: {len(worse)} {worse[:10]}")
    with open(os.path.join(HERE, "results", "1_calibration.json"), "w") as f:
        json.dump({"alpha_beta_gamma": best, "even": even, "odd": odd, "t0": T0S, "T": T, "qnms": QNMS,
                   "per_run": per_run}, f, indent=1)  # fmt: skip

    # (alpha, beta, gamma) for every run on each window alone and on all windows together, for uncertainty estimates
    jobs = [([d], [t0]) for d in data for t0 in T0S] + [([d], T0S) for d in data]
    with Pool(16) as pool:
        fits = pool.starmap(calibrate, jobs)
    params = np.array([f[0] for f in fits])
    costs = np.exp([f[1] for f in fits])
    n, k = len(data), len(T0S)
    np.savez(os.path.join(HERE, "results", "1_calibration_fits.npz"), runs=runs, chif=[d[2] for d in data], t0=T0S,
             T=T, per_window=params[:n * k].reshape(n, k, 3), per_window_residual=costs[:n * k].reshape(n, k),
             per_run=params[n * k:], per_run_residual=costs[n * k:], global_fit=best)
    print("per-window medians (alpha, beta, gamma):",
          {t0: tuple(np.round(np.median(params[:n * k].reshape(n, k, 3)[:, i], axis=0), 5)) for i, t0 in enumerate(T0S)})
