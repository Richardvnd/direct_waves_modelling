"""Calibrate the GDW constants (A, B, C) for remnant recovery with 220 + 221 + GDW, from early start times.

1_calibration.py chooses (A, B, C) to minimise the least-squares residual next to five QNMs at t0 = -5, 0, 5 M_f. Here
the target is what a ringdown analysis wants: unbiased (M_f, chi_f) when the model is 220 + 221 + GDW and the window
starts early. For each NR run, start time t0 and assumed peak time t_peak:

    1. fit 220 + 221 + GDW(A, B, C) to the (2,2) strain on [t0, t0 + T) by least squares, amplitudes free;
    2. find the best-fit remnant (M_f, chi_f): grid search, then Nelder-Mead on the residual;
    3. eps = sqrt((dM_f / M_f)^2 + dchi_f^2) against the NR remnant.

The objective is the mean of log10(eps + EPS_FLOOR) over the TRAIN runs, T0_CAL and PEAK_SHIFTS. PEAK_SHIFTS puts the
model's peak time off the true one, as the IMR peak time is uncertain in data (about +-3 M for GW150914), so that the
constants do not rely on an exact peak. (A, B, C) are found by Nelder-Mead from several starts, one per process.

The TEST runs are held out. At the end every constant set is evaluated on all runs at T0S_EVAL with the true peak.

    python 1a_calibration_advanced.py [N]        (N = 1: about 20 min on 4 cores)

N is the number of overtones next to the 220 (default 1: 220 + 221 + GDW, the content of the ringdown analysis).
Larger N is the convergence test: if the constants settle as N grows, the GDW describes a part of the signal the QNMs
cannot, rather than soaking up missing overtones.

Writes results/1a_calibration_advanced[_N<N>].json and figs/1a_calibration_advanced[_N<N>].png (no suffix for N = 1).
"""

import json
import os
import sys
from functools import cache
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # overtones 221 ... 22N next to the 220
SUFFIX = "" if N == 1 else f"_N{N}"
NAME = "recovery (220+221)" if N == 1 else f"recovery (N={N})"
RUNS = ["1449", "2569", "2136", "2145", "2089", "1167", "0305", "2160", "2099", "0178"]  # by chi_f, 0.01 to 0.95
TRAIN, TEST = RUNS[0::2], RUNS[1::2]  # as archive/17_envelopes.py
T = 60.0  # window length, M_f
DT = 0.2  # sample spacing used in the fits, M (the NR data are at 0.1 M)
T0_CAL = (-20.0, -15.0, -10.0, -5.0, 0.0)  # start times for calibration, M_f after the strain peak
PEAK_SHIFTS = (-3.0, 0.0, 3.0)  # error in the assumed peak time, M
T0S_EVAL = np.arange(-20.0, 10.1, 5.0)
EPS_FLOOR = 1e-4
# The remnant search is limited to a box around the NR remnant. With many overtones (N >= 5), near-extremal trial
# spins make the overtones so weakly damped that together they fit anything, and the global least-squares minimum moves
# to unphysical remnants (e.g. 1.5 M_f, chi = 0.96 for 0305 at t0 = 0 with N = 7, below the residual at the truth).
# Fits that end on the box edge are counted (see "edge" in the results); the same box is used for every N.
MU_BOX, CHI_BOX = 0.3, 0.3  # |trial M_f / true M_f - 1|, |trial chi_f - true chi_f|
MU_GRID = np.linspace(1 - MU_BOX, 1 + MU_BOX, 31)
CHI_STEPS = np.linspace(-CHI_BOX, CHI_BOX, 25)

SETS = {  # (A_re, B, C); "QNM only" has no GDW
    "QNM only": None,
    "archive": (0.91, 1.19, 0.008),
    "GDWstrain": (0.891, 1.627, 0.0071),  # 1_calibration.py strain; current ringdown/BayRNR
    "dwrec_h": (0.910, 1.723, 0.0079),  # archive/19_recalibrate_recovery.py strain
}
STARTS = [SETS["GDWstrain"], SETS["dwrec_h"], (0.95, 1.4, 0.005), (0.85, 2.0, 0.010)]

# Kerr frequencies M_f omega_22n(chi) for n = 0 ... N, from spline tables (calling qnm in every fit would dominate)
_CHI = np.linspace(0.0, 0.995, 400)
_W = [CubicSpline(_CHI, [complex(bayrnr.kerr.omega(2, 2, n, 1, c)) for c in _CHI]) for n in range(N + 1)]


@cache
def run(sim):
    """(t, h) on the fitting grid, and the NR remnant (M_f, chi_f)."""
    wf = bayrnr.load_sxs(f"SXS:BBH:{sim}", kind="strain", download=False)
    step = int(round(DT / np.median(np.diff(wf.times))))
    return wf.times[::step], wf[(2, 2)][::step], wf.Mf, wf.chif


def residual(t, y, t0, tp, Mf, chif, gdw):
    """Least-squares residual fraction of 220 ... 22N (+ GDW) at trial remnants (Mf, chif), arrays of equal shape."""
    Mf, chif = np.atleast_1d(Mf)[:, None], np.atleast_1d(chif)[:, None]
    w = [W(chif) / Mf for W in _W]
    w0 = w[0]
    tau = t[None, :] - t0
    cols = [np.exp(-1j * wn * tau) for wn in w]
    if gdw is not None:
        A, B, C = gdw
        wp = A * w0.real + 1j * B * w0.imag
        cols.append(np.exp(-1j * wp * tau - C / (2 * Mf**2) * ((t[None, :] - tp) ** 2 - (t0 - tp) ** 2)))
    X = np.stack(cols, axis=-1)  # (G, N, P)
    G = np.einsum("gnp,gnq->gpq", X.conj(), X)
    b = np.einsum("gnp,n->gp", X.conj(), y)
    ridge = 1e-13 * np.einsum("gpp->g", G).real[:, None, None] / len(cols)  # overtones are nearly degenerate
    a = np.linalg.solve(G + ridge * np.eye(len(cols)), b[..., None])[..., 0]
    yy = np.vdot(y, y).real
    return np.clip((yy - np.einsum("gp,gp->g", b.conj(), a).real) / yy, 1e-16, None)


def remnant_error(sim, t0_M, shift, gdw, edge=False):
    """eps of the best-fit remnant for start time t0_M (M_f after the peak) and an assumed peak at `shift` M.

    With ``edge=True``, also whether the best fit is on the edge of the search box.
    """
    t_all, h_all, Mf0, chi0 = run(sim)
    t0 = t0_M * Mf0
    w = (t_all >= t0) & (t_all < t0 + T * Mf0)
    t, y = t_all[w], h_all[w]
    lo, hi = max(0.0, chi0 - CHI_BOX), min(0.99, chi0 + CHI_BOX)
    mu, chi = np.meshgrid(MU_GRID, np.unique(np.clip(chi0 + CHI_STEPS, lo, hi)), indexing="ij")
    r = residual(t, y, t0, shift, mu.ravel() * Mf0, chi.ravel(), gdw)
    i = np.argmin(r)

    def f(x):
        if not (lo <= x[1] <= hi and abs(x[0] - 1) <= MU_BOX):
            return 1.0
        return np.log(residual(t, y, t0, shift, x[0] * Mf0, x[1], gdw)[0])

    x = minimize(f, [mu.ravel()[i], chi.ravel()[i]], method="Nelder-Mead",
                 options=dict(xatol=1e-5, fatol=1e-10)).x  # fmt: skip
    eps = float(np.hypot(x[0] - 1.0, x[1] - chi0))
    if not edge:
        return eps
    tol = 1e-3
    on_edge = abs(abs(x[0] - 1) - MU_BOX) < tol or (x[1] - lo < tol and lo > 0) or (hi - x[1] < tol)
    return eps, bool(on_edge)


def cost(gdw):
    if gdw[0] <= 0 or gdw[1] <= 0 or gdw[2] <= 0:
        return 10.0
    return np.mean([np.log10(remnant_error(s, t0, d, tuple(gdw)) + EPS_FLOOR)
                    for s in TRAIN for t0 in T0_CAL for d in PEAK_SHIFTS])  # fmt: skip


def calibrate(start):
    res = minimize(cost, start, method="Nelder-Mead",
                   options=dict(xatol=1e-4, fatol=1e-4, initial_simplex=None, maxfev=400))  # fmt: skip
    return list(res.x), float(res.fun), int(res.nfev)


def evaluate(gdw):
    """eps and box-edge flags for every run and start time in T0S_EVAL, with the true peak: {run: [... per t0]}."""
    out = {s: [remnant_error(s, t0, 0.0, gdw, edge=True) for t0 in T0S_EVAL] for s in RUNS}
    return {s: [e for e, _ in v] for s, v in out.items()}, {s: [b for _, b in v] for s, v in out.items()}


if __name__ == "__main__":
    with Pool(len(STARTS)) as pool:
        fits = pool.map(calibrate, STARTS)
    for start, (x, f, n) in zip(STARTS, fits):
        print(f"start {start} -> ({x[0]:.4f}, {x[1]:.4f}, {x[2]:.5f})  cost {f:.4f}  ({n} evaluations)")
    best = min(fits, key=lambda r: r[1])[0]
    SETS[NAME] = tuple(float(round(v, 4)) for v in best)

    with Pool(len(SETS)) as pool:
        out = dict(zip(SETS, pool.map(evaluate, SETS.values())))
    evals = {k: v[0] for k, v in out.items()}
    edges = {k: v[1] for k, v in out.items()}
    for name, gdw in SETS.items():
        n_edge = sum(map(sum, edges[name].values()))
        print(f"{name:>20} {gdw}: calibration cost {cost(gdw) if gdw else float('nan'):.4f}; "
              f"{n_edge} of {len(RUNS) * len(T0S_EVAL)} evaluation fits on the search-box edge")

    def median_eps(name, runs):
        return np.median([evals[name][s] for s in runs], axis=0)

    print("\nmedian eps = |(dM_f/M_f, dchi_f)| on the TEST runs, true peak")
    print(f"{'t0 / M_f':>20} " + " ".join(f"{t:>7.0f}" for t in T0S_EVAL))
    for name in SETS:
        print(f"{name:>20} " + " ".join(f"{e:7.4f}" for e in median_eps(name, TEST)))

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"1a_calibration_advanced{SUFFIX}.json"), "w") as f:
        json.dump({"N": N, "sets": SETS, "starts": STARTS, "fits": fits, "t0": list(T0S_EVAL), "eps": evals, "edge": edges, "box": [MU_BOX, CHI_BOX],
                   "train": TRAIN, "test": TEST}, f, indent=1)  # fmt: skip

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, runs, title in zip(axs, [TRAIN, TEST], ["train runs", "test runs (held out)"]):
        for name in SETS:
            ax.semilogy(T0S_EVAL, median_eps(name, runs), "o-", label=name)
        ax.set_title(f"{title}, median over {len(runs)}")
        ax.set_xlabel(r"$(t_0 - t_{\rm peak}) / M_f$")
    axs[0].set_ylabel(r"$\epsilon = |(\delta M_f / M_f,\ \delta\chi_f)|$, " + f"220 ... 22{N} (+ GDW)")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figs", f"1a_calibration_advanced{SUFFIX}.png"), dpi=200)
