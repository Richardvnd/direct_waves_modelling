"""Corner plots of the per-run, per-window PP^(1) constants from 0_calibration.py (results/1_calibration_fits.npz), as
(alpha, beta, gamma) and as (alpha, s*, sigma), coloured by window start time and, separately, by remnant spin."""

import sys

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring
from plot_config import PlotConfig

# python 8_corner.py [fits.npz suffix], e.g. results/11_windows_fits_T100.npz news_T100 -> figs/8_corner_*_news_T100.pdf
SRC, SUFFIX = (sys.argv[1], "_" + sys.argv[2]) if len(sys.argv) > 2 else ("results/1_calibration_fits.npz", "")
z = np.load(SRC)
GLOBAL = np.array(z["global_fit"]) if "global_fit" in z else np.array(bayrnr.core.GDW)
P, chi, T0S = z["per_window"], z["chif"], z["t0"]          # P: (runs, windows, 3)
n_run, n_win, _ = P.shape
CHI = np.repeat(chi[:, None], n_win, axis=1)
T0 = np.repeat(T0S[None, :], n_run, axis=0)


def derived(p, c):
    """(alpha, s* = -beta lambda / gamma, sigma = 1 / sqrt(gamma)); nan where gamma <= 0."""
    lam = -light_ring(c).imag
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(p[..., 2] > 0, p[..., 2], np.nan)
        return np.stack([p[..., 0], -p[..., 1] * lam / g, 1 / np.sqrt(g)], axis=-1)


SETS = {
    "abg": (P, [r"$\alpha$", r"$\beta$", r"$\gamma$"], GLOBAL, None),
    "ssig": (derived(P, CHI), [r"$\alpha$", r"$s_*\ [M]$", r"$\sigma\ [M]$"], None, derived(np.tile(GLOBAL, (n_run, 1)), chi)),
}

config = PlotConfig()
config.apply_style()


def limits(X):
    """Axis ranges: the 1st-99th percentiles of each parameter, padded by 8%."""
    x = X.reshape(-1, 3)
    x = x[np.all(np.isfinite(x), axis=1)]
    return [tuple(np.percentile(x[:, k], [1, 99]) + np.array([-1, 1]) * 0.08 * np.ptp(np.percentile(x[:, k], [1, 99])))
            for k in range(3)]


# the axis ranges always come from the paper's fits (results/1_calibration_fits.npz), so other fit files plot on the same scales
_ref = np.load("results/1_calibration_fits.npz")
_P = _ref["per_window"]
LIMS = {"abg": limits(_P), "ssig": limits(derived(_P, np.repeat(_ref["chif"][:, None], _P.shape[1], axis=1)))}


def corner(X, labels, glob, glob_run, colour_by, path, lims):
    x = X.reshape(-1, 3)
    ok = np.all(np.isfinite(x), axis=1)
    out = np.sum(ok & ~np.all([(x[:, k] >= lims[k][0]) & (x[:, k] <= lims[k][1]) for k in range(3)], axis=0))
    print(f"{path}: {out} of {ok.sum()} points outside the axes")
    fig, axes = plt.subplots(3, 3, figsize=(config.fig_width, config.fig_width), gridspec_kw=dict(hspace=0.06, wspace=0.06))
    if colour_by == "t0":
        colours = config.colormap(np.linspace(0, 0.9, n_win))
        groups = [(X[:, w].reshape(-1, 3), colours[w], rf"$t_0 = {T0S[w]:g}\,M$") for w in range(n_win)]
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(*lims[i], 30)
                if colour_by == "t0":
                    for xg, c, _ in groups:
                        ax.hist(xg[:, i], bins=bins, histtype="step", color=c, lw=0.8)
                else:
                    ax.hist(x[ok, i], bins=bins, histtype="stepfilled", color="0.75", ec="0.3", lw=0.5)
                ax.set_yticks([])
            else:
                if colour_by == "t0":
                    for xg, c, _ in groups:
                        ax.scatter(xg[:, j], xg[:, i], s=2, color=c, lw=0, alpha=0.8)
                else:
                    pts = ax.scatter(x[:, j], x[:, i], s=2, c=CHI.ravel(), cmap=config.colormap, vmin=0, vmax=1, lw=0)
                ax.set_ylim(*lims[i])
            ax.set_xlim(*lims[j])
            # the global calibration: fixed lines for (alpha, beta, gamma); alpha and sigma are spin-independent too
            for k, axis in ((j, ax.axvline), (i, ax.axhline) if i != j else (None, None)):
                if k is None:
                    continue
                v = glob[k] if glob is not None else (glob_run[0, k] if k != 1 else None)
                if v is not None:
                    axis(v, color="k", ls="--", lw=0.6, zorder=0)
            if i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j])
                ax.tick_params(axis="x", labelrotation=45, labelsize=6)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i])
                ax.tick_params(axis="y", labelsize=6)
    if colour_by == "t0":
        handles = [plt.Line2D([], [], marker="o", ls="none", ms=3, color=c, label=l) for _, c, l in groups]
        axes[0, 2].legend(handles=handles, frameon=False, fontsize=6, loc="upper right")
    else:
        cax = axes[0, 2].inset_axes([0.15, 0.55, 0.75, 0.08])
        cb = fig.colorbar(pts, cax=cax, orientation="horizontal")
        cb.set_label(r"$\chi$", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_linewidth(0.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


for name, (X, labels, glob, glob_run) in SETS.items():
    for colour_by in ("t0", "chi"):
        corner(X, labels, glob, glob_run, colour_by, f"figs/8_corner_{name}_{colour_by}{SUFFIX}.pdf", LIMS[name])
