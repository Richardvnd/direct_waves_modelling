"""Fig. 9 of arXiv:2607.19293 for GW250114 alone: (df_220, dtau_220) with and without the DW, against pSEOBNRv5PHM.

    fast_deviation_plot.py [--dw-variant dw|dwcal20|dwrec]      (needs fast_deviation.py)

Top row: 90% credible regions of (df, dtau) at each t0 for the ringdown models of fast_deviation.py, with the LVK
pSEOBNRv5PHM (domega220, dtau220) posterior. Bottom rows: median and 90% interval of df and dtau against t0, and the
joint credible level of GR (df = dtau = 0; posterior mass above the density there, lower is more consistent).
Prints the same numbers. Writes figs/deviation_fast[_<variant>].png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import fast_deviation as fd
import fast_grid as fg

PSEOB = os.path.join(fg.HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_pseobnr",
                     "pSEOBNRv5PHM_pesummary.dat")
COLORS = {"220": "#7f7f7f", "220+221": "#1f77b4", "220+DW": "#d35400", "220+221+DW": "#7b3294"}


def load(model, k, variant):
    name = model + ("" if not fd.MODELS[model][1] or variant == "dw" else "_" + variant)
    path = os.path.join(fd.OUT, name, f"t{k:g}.npz")
    if not os.path.exists(path):
        return None
    p = np.exp(np.load(path)["logp"] - np.load(path)["logp"].max())
    return p / p.sum()


def level(p, density_at):
    """Posterior mass with density above density_at (credible level of the contour through it)."""
    return p[p > density_at].sum()


def quantiles(x, w):
    c = np.cumsum(w)
    return [x[min(np.searchsorted(c, q), len(x) - 1)] for q in (0.05, 0.5, 0.95)]


def pseob():
    cols = open(PSEOB).readline().split()
    x = np.loadtxt(PSEOB, skiprows=1, usecols=[cols.index("domega220"), cols.index("dtau220")])
    return x[:, 0], x[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dw-variant", default="dw")
    ap.add_argument("--k", type=float, nargs="*", default=[-10, -5, 0, 3, 6])
    a = ap.parse_args()
    ks = a.k
    dfs, dts = pseob()
    kde = gaussian_kde(np.vstack([dfs, dts]))
    DF, DT = np.meshgrid(fd.DF, fd.DTAU, indexing="ij")
    pk = kde(np.vstack([DF.ravel(), DT.ravel()])).reshape(DF.shape)
    pk /= pk.sum()
    i0, j0 = np.argmin(abs(fd.DF)), np.argmin(abs(fd.DTAU))

    fig = plt.figure(figsize=(3.2 * len(ks), 10), layout="constrained")
    gs = fig.add_gridspec(3, len(ks), height_ratios=[1.3, 1, 1])
    top = [fig.add_subplot(gs[0, c]) for c in range(len(ks))]
    bot = [fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])]
    s_ps = [quantiles(fd.DF, pk.sum(1)), quantiles(fd.DTAU, pk.sum(0))]
    print(f"pSEOBNRv5PHM: df = {s_ps[0][1]:+.3f} [{s_ps[0][0]:+.3f}, {s_ps[0][2]:+.3f}], "
          f"dtau = {s_ps[1][1]:+.3f} [{s_ps[1][0]:+.3f}, {s_ps[1][2]:+.3f}], GR level {level(pk, pk[i0, j0]):.2f}")
    for c, k in enumerate(ks):
        ax = top[c]
        thr = np.sort(pk.ravel())[::-1][np.searchsorted(np.cumsum(np.sort(pk.ravel())[::-1]), 0.9)]
        ax.contour(DF, DT, pk, [thr], colors="k", linestyles="--", linewidths=1.2)
        for model, color in COLORS.items():
            p = load(model, k, a.dw_variant)
            if p is None:
                continue
            srt = np.sort(p.ravel())[::-1]
            thr = srt[np.searchsorted(np.cumsum(srt), 0.9)]
            ax.contourf(DF, DT, p, [thr, p.max() + 1], colors=[color], alpha=0.15)
            ax.contour(DF, DT, p, [thr], colors=[color], linewidths=1.5)
        ax.plot(0, 0, "k+", ms=10, mew=1.5)
        ax.set_title(f"t0 = {k:+g} t_M", fontsize=11)
        ax.set_xlabel("δf̂₂₂₀")
        ax.set_xlim(-0.3, 0.3)
        ax.set_ylim(-0.6, 1.0)
        ax.grid(alpha=0.3)
    top[0].set_ylabel("δτ̂₂₂₀")
    handles = [plt.Line2D([], [], color=c, lw=2, label=m) for m, c in COLORS.items()]
    handles.append(plt.Line2D([], [], color="k", ls="--", label="pSEOBNRv5PHM (LVK)"))
    top[-1].legend(handles=handles, fontsize=8, loc="upper right")

    print(f"{'model':12s} {'t0':>4s}  {'df median [90%]':>24s}  {'dtau median [90%]':>24s}  GR level")
    for j, (model, color) in enumerate(COLORS.items()):
        for k in ks:
            p = load(model, k, a.dw_variant)
            if p is None:
                continue
            q = [quantiles(fd.DF, p.sum(1)), quantiles(fd.DTAU, p.sum(0))]
            lev = level(p, p[i0, j0])
            print(f"{model:12s} {k:+4g}  {q[0][1]:+.3f} [{q[0][0]:+.3f}, {q[0][2]:+.3f}]    "
                  f"{q[1][1]:+.3f} [{q[1][0]:+.3f}, {q[1][2]:+.3f}]    {lev:.2f}")
            x = k + 0.25 * (j - 1.5)
            for row in range(2):
                bot[row].errorbar(x, q[row][1], [[q[row][1] - q[row][0]], [q[row][2] - q[row][1]]], fmt="o", ms=4,
                                  color=color, label=model if k == ks[0] else None)
    for row, (lab, s) in enumerate(zip(("δf̂₂₂₀", "δτ̂₂₂₀"), s_ps)):
        bot[row].axhspan(s[0], s[2], color="k", alpha=0.08, label="pSEOBNRv5PHM 90%")
        bot[row].axhline(0, color="k", lw=0.8)
        bot[row].set_ylabel(lab)
        bot[row].set_xticks(ks)
        bot[row].grid(alpha=0.3)
    bot[1].set_xlabel("t0 − t_peak [t_M]")
    bot[0].legend(fontsize=8, ncol=5)
    v = "" if a.dw_variant == "dw" else f" ({a.dw_variant})"
    fig.suptitle(f"GW250114: fractional deviations of the 220, remnant from the IMR posterior (90%){v}")
    path = os.path.join(fg.HERE, "figs", "deviation_fast" + ("" if a.dw_variant == "dw" else "_" + a.dw_variant)
                        + ".png")
    fig.savefig(path, dpi=100)
    print("Saved ->", path)


if __name__ == "__main__":
    main()
