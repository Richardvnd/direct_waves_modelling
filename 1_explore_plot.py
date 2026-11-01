"""Figures from 1_explore: maps of the fraction of the QNM-only residual removed by the extra term, and the best
frequency against t0 for each QNM content."""

import sys

import matplotlib.pyplot as plt
import numpy as np

import core

SIMS = sys.argv[1:] or ["0004", "0010", "2483", "0305"]
SHOW_T0 = [-5.0, 0.0, 5.0, 10.0, 15.0]
T = 15.0

for sim in SIMS:
    d = core.read(f"1_explore_{sim}.pkl")
    x, y, chif = d["x"], d["y"], d["chif"]
    names = list(d["contents"])
    lr = core.dw_lr(chif)
    qnms = {f"{n}": core.kerr((2, 2, n, 1), chif) for n in range(8)}
    fig, axs = plt.subplots(len(names), len(SHOW_T0), figsize=(3 * len(SHOW_T0), 2.6 * len(names)), sharex=True,
                            sharey=True)
    for i, name in enumerate(names):
        for j, t0 in enumerate(SHOW_T0):
            g = d["grids"][(name, T, t0)]
            frac = (g["dchi2"] / g["chi2_qnm"]).reshape(len(x), len(y))
            ax = axs[i, j]
            im = ax.pcolormesh(x, y, frac.T, vmin=0, vmax=1, cmap="viridis", shading="auto")
            k = np.argmax(g["dlogL"]); bx, by = x[k // len(y)], y[k % len(y)]
            ax.plot(bx, by, "r*", ms=9)
            ax.plot(lr.real, -lr.imag, "wo", mfc="none", ms=8, mew=1.5)
            for n, w in qnms.items():
                ax.text(w.real, -w.imag, n, color="w", fontsize=7, ha="center", va="center")
            if i == 0:
                ax.set_title(f"t0 = {t0:g} M")
            if j == 0:
                ax.set_ylabel(f"{name}\n-Im w")
            if i == len(names) - 1:
                ax.set_xlabel("Re w")
    fig.colorbar(im, ax=axs, label="fraction of QNM-only chi^2 removed", shrink=0.6)
    fig.suptitle(f"SXS {sim} (chi_f = {chif:.3f}), (2,2) news, T = {T:g} M. star: best; circle: light-ring line; "
                 f"digits: (2,2,n) Kerr")
    fig.savefig(f"figs/1_explore_maps_{sim}.png", dpi=80)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for name in names:
        for T_, ls in ((15.0, "-"), (40.0, ":")):
            best, frac = [], []
            for t0 in d["t0"]:
                g = d["grids"][(name, T_, t0)]
                k = np.argmax(g["dlogL"])
                best.append((x[k // len(y)], y[k % len(y)]))
                frac.append(g["dchi2"][k] / g["chi2_qnm"])
            best = np.array(best)
            l, = axs[0].plot(d["t0"], best[:, 0], ls, label=f"{name}, T={T_:g}" if ls == "-" else None)
            axs[1].plot(d["t0"], best[:, 1], ls, color=l.get_color())
            axs[2].plot(d["t0"], frac, ls, color=l.get_color())
    axs[0].axhline(lr.real, color="k", ls="--"); axs[1].axhline(-lr.imag, color="k", ls="--")
    axs[0].axhline(qnms["0"].real, color="0.6", ls=":"); axs[1].axhline(-qnms["1"].imag, color="0.6", ls=":")
    axs[0].set_ylabel("best Re w"); axs[1].set_ylabel("best -Im w"); axs[2].set_ylabel("fraction of chi^2 removed")
    for ax in axs:
        ax.set_xlabel("t0 [M]")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"SXS {sim}: dashed = light-ring line, dotted = (2,2,0) Re and (2,2,1) damping")
    fig.tight_layout()
    fig.savefig(f"figs/1_explore_best_{sim}.png", dpi=80)
    plt.close(fig)
