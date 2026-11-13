"""Drift of the PP^(1) envelope |h_PP(s)| = exp(-beta lambda s - gamma s^2 / 2), normalised to its peak, with remnant
spin (top) and with the window start time (bottom), for the current calibration (bayrnr.core.GDW: (2,2) news of the
114 runs, (2,2,0), (2,2,1), their mirrors and (3,2,0), T = 100 M windows starting at t0 = -15..0 M; 11_windows.py).
Top: calibrations on each of 6 equal-count spin bins (solid) against the global constants at the bin's median spin
(dashed). Bottom: calibrations on all runs with a single window starting at each t0 (solid; -20 M for comparison) against
the global constants (dashed), at the median spin of the runs. Calibrations are cached in results/7b_envelopes.json."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import json
import sys

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring
from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("windows11", os.path.join(HERE, "11_windows.py"))
w11 = importlib.util.module_from_spec(spec)
sys.modules["windows11"] = w11            # so that the worker processes can unpickle its functions
_argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(w11)
sys.argv = _argv

N_BINS = 6
T0S = (-20.0, -15.0, -10.0, -5.0, 0.0)
T = 100.0
QNMS = w11.MODESETS["paper (220, 221, mirrors, 320)"]
CACHE = os.path.join(HERE, "results", "7b_envelopes.json")


def envelope(s, beta, gamma, c):
    """Peak-normalised Gaussian envelope of PP^(1) at spin c."""
    lam = -light_ring(c).imag
    log = -beta * lam * s - 0.5 * gamma * s**2
    return np.exp(log - log.max())


if __name__ == "__main__":
    z = np.load(w11.DATA, allow_pickle=True)
    data = list(zip(z["s"], z["n"], z["chif"]))
    chi = np.array(z["chif"], float)
    edges = np.quantile(chi, np.linspace(0, 1, N_BINS + 1))
    bins = [np.flatnonzero((chi >= lo) & (chi <= hi if i == N_BINS - 1 else chi < hi))
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    centres = [float(np.median(chi[b])) for b in bins]

    cals = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    jobs = {f"bin {i}": ([data[j] for j in b], (-15.0, -10.0, -5.0, 0.0)) for i, b in enumerate(bins)}
    jobs.update({f"t0 {t0:g}": (data, (t0,)) for t0 in T0S})
    for key, (d, t0s) in jobs.items():
        if key not in cals:
            x, c, _, n = w11.calibrate_parallel(d, t0s, T, QNMS, tuple(bayrnr.core.GDW))
            cals[key] = x
            with open(CACHE, "w") as f:
                json.dump(cals, f, indent=1)
            print(f"{key}: {np.round(x, 5)} ({n} evaluations)", flush=True)

    config = PlotConfig()
    config.apply_style()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(config.fig_width, 1.6 * config.fig_height),
                             gridspec_kw=dict(hspace=0.0))
    s = np.linspace(-50, 30, 1601)
    g = bayrnr.core.GDW
    lam = lambda c: -light_ring(c).imag
    print(f"global {g}")
    for i, (c, colour) in enumerate(zip(centres, config.colormap(np.linspace(0, 0.9, N_BINS)))):
        a, b, gm = cals[f"bin {i}"]
        axes[0].plot(s, envelope(s, b, gm, c), color=colour, label=rf"$\chi = {c:.2f}$")
        axes[0].plot(s, envelope(s, g[1], g[2], c), color=colour, ls="--", lw=0.7)
        print(f"chi = {c:.2f}: s* = {-b * lam(c) / gm:6.1f} sigma = {gm ** -0.5:5.1f} | global s* = "
              f"{-g[1] * lam(c) / g[2]:6.1f} sigma = {g[2] ** -0.5:5.1f}")
    c = float(np.median(chi))
    for t0, colour in zip(T0S, config.colors2(len(T0S))):
        a, b, gm = cals[f"t0 {t0:g}"]
        axes[1].plot(s, envelope(s, b, gm, c), color=colour, label=rf"$t_0 = {t0:g}\,M$")
        print(f"t0 = {t0:+3.0f}: s* = {-b * lam(c) / gm:6.1f} sigma = {gm ** -0.5:5.1f} (chi = {c:.2f})")
    axes[1].plot(s, envelope(s, g[1], g[2], c), color="k", ls="--", lw=0.7, label="global")
    for ax in axes:   # legend in a band at the top, with the axis raised just enough to clear it
        ax.set_ylabel(r"$|h_{\mathrm{PP}}| / \max |h_{\mathrm{PP}}|$")
        legend = ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=3, columnspacing=1.2, borderaxespad=0.3)
        fig.canvas.draw()
        ax.set_ylim(0, 1.0 / (legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.03))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0] if ax is axes[1] else [0.25, 0.5, 0.75, 1.0])
    axes[1].set_xlabel(r"$t - t_{\mathrm{peak}}\ [M]$")
    axes[1].set_xlim(s[0], s[-1])
    fig.savefig("figs/7b_envelopes.pdf", bbox_inches="tight")
