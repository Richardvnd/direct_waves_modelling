"""Kerr test of the 221 in GW250114 with and without the DW: (df_221, dg_221) against start time.

    fast_deviation221_plot.py        (needs fast_deviation.py 220+d221 220+d221+DW [--dw-variant dwrec])

Deviations as in ringdown: f_221 = f_Kerr e^df, g_221 = g_Kerr e^dg, flat priors df in [-0.8, 0.8], dg in [-0.5, 0.5].
Top row: 90% regions at each t0 for the grid fits (remnant from the IMR posterior) of 220+d221, 220+d221+DW (tied) and
220+d221+DW (dwrec); where they exist, the LVK ringdown 220+d221 posterior (data release, (M, chi) free) and our NUTS
reruns with (M, chi) free, with and without the tied DW (rerun.py 220+d221 [--dw]). Bottom: median and 90% interval
of df and dg against t0 (prior range shaded), and the Savage-Dickey ln B for Kerr (df = dg = 0) against the deviated
221: ln[p(0, 0 | d) / pi(0, 0)]; ~0 when the data say nothing about the 221. Writes figs/deviation221_fast.png.
"""

import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import fast_deviation as fd
import fast_grid as fg

KS = [-10, -5, -3, 0, 3, 6, 9]
GRID = {"220+d221": ("220 + δ221", "#1f77b4"), "220+d221+DW": ("220 + δ221 + DW (tied)", "#d35400"),
        "220+d221+DW_dwrec": ("220 + δ221 + DW (recalibrated)", "#1a9850")}
LVK_DIR = os.path.join(fg.HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_ringdown_results", "results",
                       "220+221", "start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_df221_dg221_broad_40Ksamps", "engine")
PRIOR = (-0.8, 0.8, -0.5, 0.5)


def load_grid(name, k):
    path = os.path.join(fd.OUT, name, f"t{k:g}.npz")
    if not os.path.exists(path):
        return None
    r = np.load(path)
    p = np.exp(r["logp"] - r["logp"].max())
    return p / p.sum()


def load_lvk(k):
    for path in glob.glob(os.path.join(LVK_DIR, "*", "result.nc")):
        if abs((float(os.path.basename(os.path.dirname(path))) - fg.T0_REF) / fg.T_M - k) < 0.05:
            with h5py.File(path) as f:
                return f["posterior"]["df"][..., 1].ravel(), f["posterior"]["dg"][..., 1].ravel()
    return None


def load_nuts(name, k):
    path = os.path.join(fg.HERE, "results", name, f"t{k:g}.npz")
    if not os.path.exists(path):
        return None
    r = np.load(path)
    return r["df"][:, 1], r["dg"][:, 1]


def hpd(p, q=0.9):
    s = np.sort(p.ravel())[::-1]
    return s[np.searchsorted(np.cumsum(s), q)]


def kde_on_grid(x, y, X, Y):
    p = gaussian_kde(np.vstack([x[::4], y[::4]]))(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    return p / p.sum()


def quantiles(x, w):
    c = np.cumsum(w)
    return [x[min(np.searchsorted(c, q), len(x) - 1)] for q in (0.05, 0.5, 0.95)]


def main():
    X, Y = np.meshgrid(fd.DF221, fd.DG221, indexing="ij")
    cell = (fd.DF221[1] - fd.DF221[0]) * (fd.DG221[1] - fd.DG221[0])
    prior_density = 1.0 / ((PRIOR[1] - PRIOR[0]) * (PRIOR[3] - PRIOR[2]))
    i0, j0 = np.argmin(abs(fd.DF221)), np.argmin(abs(fd.DG221))

    fig = plt.figure(figsize=(2.6 * len(KS), 11), layout="constrained")
    gs = fig.add_gridspec(4, len(KS), height_ratios=[1.4, 1, 1, 1])
    top = [fig.add_subplot(gs[0, c]) for c in range(len(KS))]
    bot = [fig.add_subplot(gs[r, :]) for r in (1, 2, 3)]
    print(f"{'model':34s} {'t0':>4s}  {'df221 median [90%]':>24s}  {'dg221 median [90%]':>24s}  ln B(Kerr)")
    for c, k in enumerate(KS):
        ax = top[c]
        ax.add_patch(plt.Rectangle((PRIOR[0], PRIOR[2]), PRIOR[1] - PRIOR[0], PRIOR[3] - PRIOR[2], fill=False,
                                   ec="0.6", ls=":"))
        for j, (name, (label, color)) in enumerate(GRID.items()):
            p = load_grid(name, k)
            if p is None:
                continue
            ax.contourf(X, Y, p, [hpd(p), p.max() + 1], colors=[color], alpha=0.15)
            ax.contour(X, Y, p, [hpd(p)], colors=[color], linewidths=1.5)
            q = [quantiles(fd.DF221, p.sum(1)), quantiles(fd.DG221, p.sum(0))]
            lnb = np.log(p[i0, j0] / cell / prior_density)
            print(f"{label:34s} {k:+4g}  {q[0][1]:+.2f} [{q[0][0]:+.2f}, {q[0][2]:+.2f}]    "
                  f"{q[1][1]:+.2f} [{q[1][0]:+.2f}, {q[1][2]:+.2f}]    {lnb:+.2f}")
            x = k + 0.3 * (j - 1)
            for row in range(2):
                bot[row].errorbar(x, q[row][1], [[q[row][1] - q[row][0]], [q[row][2] - q[row][1]]], fmt="o", ms=4,
                                  color=color, label=label if c == 0 else None)
            bot[2].plot(x, lnb, "o", ms=5, color=color, label=label if c == 0 else None)
        for samples, ls, label in ((load_lvk(k), "--", "LVK ringdown, (M, χ) free"),
                                   (load_nuts("220+d221", k), ":", "NUTS rerun, (M, χ) free"),
                                   (load_nuts("220+d221_dw", k), "-.", "NUTS rerun + DW, (M, χ) free")):
            if samples is None:
                continue
            p = kde_on_grid(*samples, X, Y)
            ax.contour(X, Y, p, [hpd(p)], colors=["#d35400" if "DW" in label else "k"], linestyles=ls, linewidths=1.2)
        ax.plot(0, 0, "k+", ms=10, mew=1.5)
        ax.set_title(f"t0 = {k:+g} t_M", fontsize=11)
        ax.set_xlabel("δf₂₂₁")
        ax.set_xlim(-0.85, 0.85)
        ax.set_ylim(-0.55, 0.55)
        ax.grid(alpha=0.3)
    top[0].set_ylabel("δγ₂₂₁")
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for l, c in GRID.values()]
    handles += [plt.Line2D([], [], color="k", ls="--", label="LVK ringdown, (M, χ) free"),
                plt.Line2D([], [], color="k", ls=":", label="NUTS rerun, (M, χ) free"),
                plt.Line2D([], [], color="#d35400", ls="-.", label="NUTS rerun + DW, (M, χ) free")]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=8)
    for row, (lab, lo, hi) in enumerate((("δf₂₂₁", PRIOR[0], PRIOR[1]), ("δγ₂₂₁", PRIOR[2], PRIOR[3]))):
        bot[row].axhspan(lo, hi, color="k", alpha=0.05)
        bot[row].axhline(0, color="k", lw=0.8)
        bot[row].set_ylabel(lab + " (prior shaded)")
    bot[2].axhline(0, color="k", lw=0.8)
    bot[2].set_ylabel("ln B (Kerr 221 vs deviated)")
    bot[2].set_yscale("symlog", linthresh=2)
    for ax in bot:
        ax.set_xticks(KS)
        ax.grid(alpha=0.3)
    bot[-1].set_xlabel("t0 − t_peak [t_M]")
    bot[2].legend(fontsize=8)
    fig.suptitle("GW250114: Kerr test of the 221 with and without the DW (remnant from the IMR posterior; 90%)")
    path = os.path.join(fg.HERE, "figs", "deviation221_fast.png")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    print("Saved ->", path)


if __name__ == "__main__":
    main()
