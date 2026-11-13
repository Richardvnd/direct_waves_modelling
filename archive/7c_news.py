"""The 0_calibration.py fit (five fixed QNMs + PP^(1), t0 in {-5, 0, 5}, T = 15) per run and per spin bin with a different
clock and data: (i) strain, s from the (2,2) strain peak (as 7_spin_dependence.py); (ii) strain, s from the (2,2) news peak;
(iii) news, s from the news peak. Plots the PP envelope peak s* and width sigma against chi for each."""

import argparse
import importlib.util
import os
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from core import light_ring, load_cce
from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("calibration", os.path.join(HERE, "0_calibration.py"))
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

N_BINS = 6
DATA = os.path.join(HERE, "results", "7c_news_data.npz")
FITS = os.path.join(HERE, "results", "7c_news_fits.npz")
VARIANTS = {"strain, strain-peak clock": "strain", "strain, news-peak clock": "strain_n", "news, news-peak clock": "news"}


def peak(t, y):
    """Peak time of |y|, refined by a parabola through the three samples about the maximum."""
    i = int(np.argmax(np.abs(y)))
    a = np.abs(y[i - 1:i + 2])
    return t[i] + 0.5 * (a[0] - a[2]) / (a[0] - 2 * a[1] + a[2]) * (t[1] - t[0])


def load(run):
    """(s, strain, news, d_news, chi): s in M_f from the (2,2) strain peak over [-15, 45); d_news = news peak - strain peak."""
    wf = {k: load_cce(run.split(":")[-1], k) if "ExtCCE" in run else bayrnr.load_sxs(run, kind=k, download=False)
          for k in ("strain", "news")}
    s, h = wf["strain"].times / wf["strain"].Mf, np.asarray(wf["strain"][(2, 2)])
    n = np.interp(s, wf["news"].times / wf["news"].Mf, np.asarray(wf["news"][(2, 2)]).real) + 1j * np.interp(
        s, wf["news"].times / wf["news"].Mf, np.asarray(wf["news"][(2, 2)]).imag)
    near = np.abs(s) < 60
    t_h, t_n = peak(s[near], h[near]), peak(s[near], n[near])
    s = s - t_h
    keep = (s >= -15) & (s < 45)
    return s[keep], h[keep], n[keep], t_n - t_h, wf["strain"].chif


def fit(data):
    res = minimize(cal.cost, bayrnr.core.GDW, args=(data,), method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
    return res.x


def derived(p, c):
    """(alpha, s* = -beta lambda / gamma, sigma = 1 / sqrt(gamma))."""
    p = np.atleast_2d(p)
    lam = -light_ring(np.asarray(c)).imag
    return np.column_stack([p[:, 0], -p[:, 1] * lam / p[:, 2], 1 / np.sqrt(p[:, 2])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    runs = cal.simulations()

    if os.path.exists(DATA):
        z = np.load(DATA, allow_pickle=True)
        raw = list(zip(z["s"], z["h"], z["n"], z["d"], z["chif"]))
    else:
        with Pool(16) as pool:
            raw = pool.map(load, runs)
        obj = lambda k: np.array([r[k] for r in raw], dtype=object)
        np.savez(DATA, runs=runs, s=obj(0), h=obj(1), n=obj(2), d=[r[3] for r in raw], chif=[r[4] for r in raw])
    chi = np.array([r[4] for r in raw])
    d_news = np.array([r[3] for r in raw])
    sets = {"strain": [(s, h, c) for s, h, n, d, c in raw],
            "strain_n": [(s - d, h, c) for s, h, n, d, c in raw],
            "news": [(s - d, n, c) for s, h, n, d, c in raw]}
    edges = np.quantile(chi, np.linspace(0, 1, N_BINS + 1))
    bins = [np.flatnonzero((chi >= lo) & (chi <= hi if i == N_BINS - 1 else chi < hi))
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]

    if os.path.exists(FITS) and not args.refit:
        f = np.load(FITS)
        res = {k: (f[k + "_run"], f[k + "_bin"], f[k + "_all"]) for k in sets}
    else:
        res = {}
        with Pool(16) as pool:
            for k, data in sets.items():
                jobs = [[d] for d in data] + [[data[i] for i in b] for b in bins] + [data]
                out = np.array(pool.map(fit, jobs))
                res[k] = (out[:len(data)], out[len(data):-1], out[-1])
        np.savez(FITS, **{f"{k}_{t}": v for k, r in res.items() for t, v in zip(("run", "bin", "all"), r)})

    centres = np.array([np.median(chi[b]) for b in bins])
    config = PlotConfig()
    config.apply_style()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(config.fig_width, 1.5 * config.fig_height),
                             gridspec_kw=dict(hspace=0.0))
    colours = [config.colors[1], config.color_bounce, config.color_lr]
    for (label, k), colour in zip(VARIANTS.items(), colours):
        d_run, d_bin = derived(res[k][0], chi), derived(res[k][1], centres)
        for ax, j in zip(axes, (1, 2)):
            ax.scatter(chi, d_run[:, j], s=3, color=colour, alpha=0.35, lw=0, zorder=2)
            ax.plot(centres, d_bin[:, j], "s-", ms=3, color=colour, mec="k", mew=0.3, label=label, zorder=3)
    axes[0].set_ylabel(r"$s_*\ [M]$")
    axes[1].set_ylabel(r"$\sigma\ [M]$")
    axes[1].set_xlabel(r"$\chi$")
    axes[0].set_ylim(-35, 10)
    axes[1].set_ylim(5, 16)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.savefig("figs/7c_news.pdf", bbox_inches="tight")

    print(f"news peak - strain peak: bins {[round(float(np.median(d_news[b])), 1) for b in bins]}")
    for label, k in VARIANTS.items():
        a, b_, g = res[k][2]
        print(f"{label:28s} global (alpha, beta, gamma) = ({a:.4f}, {b_:.4f}, {g:.5f}), cost {np.exp(cal.cost(res[k][2], sets[k])):.2e}")
        d_bin, d_run = derived(res[k][1], centres), derived(res[k][0], chi)
        print("    s*    " + " ".join(f"{v:6.1f}" for v in d_bin[:, 1]) + f"   corr(chi) {np.corrcoef(chi, d_run[:, 1])[0, 1]:+.2f}")
        print("    sigma " + " ".join(f"{v:6.1f}" for v in d_bin[:, 2]) + f"   corr(chi) {np.corrcoef(chi, d_run[:, 2])[0, 1]:+.2f}")
        print("    alpha " + " ".join(f"{v:6.3f}" for v in d_bin[:, 0]))
