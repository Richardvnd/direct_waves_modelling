"""Spin dependence of the PP^(1) constants (alpha, beta, gamma): the 0_calibration.py fit repeated for each run on its own
and for bins in remnant spin, against the global calibration (bayrnr.core.GDW)."""

import argparse
import importlib.util
import os
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from core import light_ring
from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("calibration", os.path.join(HERE, "0_calibration.py"))
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

N_BINS = 6                       # equal-count bins in chi
CACHE = os.path.join(HERE, "results", "7_spin_dependence.npz")
NAMES = [r"$\alpha$", r"$s_* = -\beta\lambda/\gamma\ [M]$", r"$\sigma = 1/\sqrt{\gamma}\ [M]$"]


def fit(data):
    """(alpha, beta, gamma) minimising the calibration cost over `data`, from the global constants."""
    res = minimize(cal.cost, bayrnr.core.GDW, args=(data,), method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
    return res.x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true", help="ignore the cached fits")
    args = parser.parse_args()

    runs = cal.simulations()
    z = np.load(cal.CACHE, allow_pickle=True)
    assert list(z["runs"]) == runs
    data = list(zip(z["s"], z["y"], z["chif"]))
    chi = np.array([d[2] for d in data])

    edges = np.quantile(chi, np.linspace(0, 1, N_BINS + 1))
    bins = [np.flatnonzero((chi >= lo) & (chi <= hi if i == N_BINS - 1 else chi < hi))
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    if os.path.exists(CACHE) and not args.refit:
        c = np.load(CACHE)
        per_run, per_bin = c["per_run"], c["per_bin"]
    else:
        with Pool(16) as pool:
            per_run = np.array(pool.map(fit, [[d] for d in data]))
            per_bin = np.array(pool.map(fit, [[data[i] for i in b] for b in bins]))
        np.savez(CACHE, per_run=per_run, per_bin=per_bin)

    # mass ratios from the simulation list, for colour
    spec_s = importlib.util.spec_from_file_location("simulations", cal.SIM_FILE)
    sims = importlib.util.module_from_spec(spec_s)
    spec_s.loader.exec_module(sims)
    q = np.array([{r["id"]: float(r["q"]) for r in sims.read_sims()}[run] for run in runs])

    def derived(p, c):
        """(alpha, envelope peak s* = -beta lambda / gamma, width 1 / sqrt(gamma)) of constants p at spin c."""
        p = np.atleast_2d(p)
        lam = -light_ring(np.asarray(c)).imag
        return np.column_stack([p[:, 0], -p[:, 1] * lam / p[:, 2], 1 / np.sqrt(p[:, 2])])

    centres = np.array([np.median(chi[b]) for b in bins])
    d_run, d_bin = derived(per_run, chi), derived(per_bin, centres)
    chi_line = np.linspace(chi.min(), chi.max(), 200)
    d_glob = derived(np.tile(bayrnr.core.GDW, (len(chi_line), 1)), chi_line)

    config = PlotConfig()
    config.apply_style()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(config.fig_width, 2.0 * config.fig_height),
                             gridspec_kw=dict(hspace=0.0))
    for k, (ax, name) in enumerate(zip(axes, NAMES)):
        pts = ax.scatter(chi, d_run[:, k], c=q, cmap=config.colormap, vmin=1, vmax=8, s=5, edgecolors="k",
                         linewidths=0.1, zorder=3)
        ax.errorbar(centres, d_bin[:, k], xerr=[centres - edges[:-1], edges[1:] - centres], fmt="s", ms=3,
                    color=config.color_bounce, mec="k", mew=0.3, elinewidth=0.8, capsize=0, zorder=4)
        ax.plot(chi_line, d_glob[:, k], color="0.35", ls="--", lw=0.8, zorder=2)
        ax.set_ylabel(name)
    axes[-1].set_xlabel(r"$\chi$")
    cbar = fig.colorbar(pts, ax=axes, pad=0.02, aspect=40)
    cbar.set_label(r"$q$")
    cbar.outline.set_linewidth(0.5)
    fig.savefig("figs/7_spin_dependence.pdf", bbox_inches="tight")

    print("bin  chi range        alpha    beta     gamma    n")
    for b, (lo, hi), p in zip(bins, zip(edges[:-1], edges[1:]), per_bin):
        print(f"     {lo:.3f}-{hi:.3f}   {p[0]:.4f}  {p[1]:.4f}  {p[2]:.5f}  {len(b)}")
    print("bin centre chi   s*      sigma")
    for c, d in zip(centres, d_bin):
        print(f"     {c:.3f}       {d[1]:6.2f}  {d[2]:6.2f}")
    for k, name in enumerate(["s*", "sigma"], 1):
        print(f"per-run {name}: median {np.median(d_run[:, k]):.2f}, corr with chi {np.corrcoef(chi, d_run[:, k])[0, 1]:+.2f}")
    for k, name in enumerate("alpha beta gamma".split()):
        print(f"per-run {name}: median {np.median(per_run[:, k]):.4f}, corr with chi {np.corrcoef(chi, per_run[:, k])[0, 1]:+.2f}")
