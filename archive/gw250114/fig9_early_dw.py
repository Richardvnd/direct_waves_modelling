"""fig9_early with the 222 replaced by the DW: three components, M and chi, and the same priors in every panel.

    fig9_early_dw.py [strain]     (needs fast_grid.py 220+221+222 and 220+221_hi --dw yes / --dw dwrec, or with
                                   "strain" --dw dw_h / --dw dwrec_h)

Panels: 220+221+222 | 220+221+DW (tied) | 220+221+DW (recovery-calibrated, fast_grid.DW_VARIANTS["dwrec"]), 90%
regions at t0 = -20 ... 10 t_M in steps of 5, with IMR. All three use the 220+221+222 run's a_scale_max (5e-19), so
they differ only in the third column. With "strain", the DWs are the strain calibrations (dw_h: the tied DW converted
to strain; dwrec_h: recalibrated for recovery on strain). Prints the IMR credible level, the 90% area and ln Z against
220+221+222. Writes figs/fig9_early_dw[_strain].png.
"""

import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from fast_grid_plots import FIGS, GRID, grid_contour, imr, kde_contour, level_at, normalised

KS = list(range(-20, 11, 5))
STRAIN = len(sys.argv) > 1 and sys.argv[1] == "strain"
PANELS = [("220+221+222", "220+221+222"), ("220+221_hi_dw", "220+221 + DW (tied)"),
          ("220+221_hi_dwrec", "220+221 + DW (recalibrated)")]
if STRAIN:
    PANELS = [PANELS[0], ("220+221_hi_dw_h", "220+221 + DW (tied, as strain)"),
              ("220+221_hi_dwrec_h", "220+221 + DW (recalibrated on strain)")]


def load(name):
    out = {}
    for path in glob.glob(os.path.join(GRID, name, "t*.npz")):
        d = np.load(path)
        out[float(os.path.basename(path)[1:-4])] = (d["M"], d["chi"], d["logp"])
    return out


def main():
    imr_m, imr_c = imr()
    point = (np.median(imr_m), np.median(imr_c))
    res = {name: load(name) for name, _ in PANELS}
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True)
    cmap = plt.cm.viridis
    for ax, (name, title) in zip(axs, PANELS):
        kde_contour(ax, imr_m, imr_c, colors="k", linewidths=1.5)
        ax.plot([], [], "k-", lw=1.5, label="IMR")
        for i, k in enumerate(KS):
            c = cmap(0.92 * i / (len(KS) - 1))
            grid_contour(ax, *res[name][k], colors=[c], linewidths=1.6)
            ax.plot([], [], color=c, lw=1.6, label=rf"$t_0 = {k:+d}\,t_M$" if k else r"$t_0 = 0$")
        ax.set_title(title)
        ax.set_xlim(50, 100)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel(r"$(1+z)\,M_f\ [M_\odot]$")
        ax.legend(loc="lower right", fontsize=8.5)
    axs[0].set_ylabel(r"$\chi_f$")
    fig.suptitle("Three components, (M, χ) free, a_scale_max = 5e-19 throughout: the 222 against the DW (90%)")
    fig.tight_layout()
    path = os.path.join(FIGS, "fig9_early_dw_strain.png" if STRAIN else "fig9_early_dw.png")
    fig.savefig(path, dpi=150)
    print("Saved ->", path)
    print(f"{'t0':>4s}" + "".join(f"{t:>34s}" for _, t in PANELS))
    print(f"{'':4s}" + "  IMR level / 90% area / ln Z - ln Z(222)" * 0 + "".join(f"{'level  area  dlnZ':>34s}" for _ in PANELS))
    for k in KS:
        z222 = logsumexp(res["220+221+222"][k][2])
        row = f"{k:+4d}"
        for name, _ in PANELS:
            M, chi, lp = res[name][k]
            p = normalised(lp)
            dM, dc = M[1] - M[0], chi[1] - chi[0]
            s = np.sort(p.ravel())[::-1]
            area = np.searchsorted(np.cumsum(s), 0.9) * dM * dc
            row += f"{level_at(M, chi, p, point):>20.2f} {area:5.2f} {logsumexp(lp) - z222:+7.1f}"
        print(row)


if __name__ == "__main__":
    main()
