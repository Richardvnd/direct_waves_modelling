"""The per-run, per-window PP^(1) constants of 8_corner.py for strain and news, each with 15 M and 100 M windows (paper
QNMs, t0 = -15, -10, -5, 0 M from the strain peak), overlaid on one corner plot per parametrisation, on the axes of
8_corner.py (the paper's strain, T = 15 fits). Stars mark each configuration's global calibration where it exists.
Writes figs/8b_corner_compare_{abg,ssig}.pdf and prints medians and interquartile ranges per window."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring
from plot_config import PlotConfig

FILES = {  # label: fits file in the format of results/1_calibration_fits.npz
    r"strain, $T = 15\,M$ (paper)": "results/1_calibration_fits.npz",
    r"news, $T = 15\,M$": "results/11_windows_fits_news_T15.npz",
    r"strain, $T = 100\,M$": "results/11_windows_fits_strain_T100.npz",
    r"news, $T = 100\,M$": "results/11_windows_fits_news_T100.npz",
}


def derived(p, c):
    """(alpha, s* = -beta lambda / gamma, sigma = 1 / sqrt(gamma)); nan where gamma <= 0."""
    lam = -light_ring(c).imag
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(p[..., 2] > 0, p[..., 2], np.nan)
        return np.stack([p[..., 0], -p[..., 1] * lam / g, 1 / np.sqrt(g)], axis=-1)


def limits(X):
    """As 8_corner.py: the 1st-99th percentiles of each parameter, padded by 8%."""
    x = X.reshape(-1, 3)
    x = x[np.all(np.isfinite(x), axis=1)]
    return [tuple(np.percentile(x[:, k], [1, 99]) + np.array([-1, 1]) * 0.08 * np.ptp(np.percentile(x[:, k], [1, 99])))
            for k in range(3)]


SETS = {}
for label, path in FILES.items():
    z = np.load(path)
    P = z["per_window"]
    CHI = np.repeat(z["chif"][:, None], P.shape[1], axis=1)
    SETS[label] = dict(abg=P, ssig=derived(P, CHI), t0=z["t0"],
                       glob=np.array(z["global_fit"]) if "global_fit" in z else None)
ref = SETS[r"strain, $T = 15\,M$ (paper)"]
LIMS = {k: limits(ref[k]) for k in ("abg", "ssig")}
LABELS = {"abg": [r"$\alpha$", r"$\beta$", r"$\gamma$"], "ssig": [r"$\alpha$", r"$s_*\ [M]$", r"$\sigma\ [M]$"]}

config = PlotConfig()
config.apply_style()
COLOURS = ["0.45", config.color_lr, config.color_bounce, config.colors[4]]   # paper set in grey as the reference

for name in ("abg", "ssig"):
    lims = LIMS[name]
    fig, axes = plt.subplots(3, 3, figsize=(config.fig_width, config.fig_width), gridspec_kw=dict(hspace=0.06, wspace=0.06))
    for (label, d), colour in zip(SETS.items(), COLOURS):
        x = d[name].reshape(-1, 3)
        for i in range(3):
            for j in range(3):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                    continue
                if i == j:
                    ax.hist(x[np.isfinite(x[:, i]), i], bins=np.linspace(*lims[i], 30), histtype="step", color=colour, lw=0.9)
                    ax.set_yticks([])
                else:
                    ax.scatter(x[:, j], x[:, i], s=2, color=colour, lw=0, alpha=0.6)
                    if name == "abg" and d["glob"] is not None:
                        ax.plot(d["glob"][j], d["glob"][i], "*", ms=7, color=colour, mec="k", mew=0.4, zorder=5)
                    ax.set_ylim(*lims[i])
                ax.set_xlim(*lims[j])
                if i < 2:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(LABELS[name][j])
                    ax.tick_params(axis="x", labelrotation=45, labelsize=6)
                if j > 0 or i == 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(LABELS[name][i])
                    ax.tick_params(axis="y", labelsize=6)
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=3, color=c, label=l) for l, c in zip(SETS, COLOURS)]
    axes[0, 2].legend(handles=handles, frameon=False, fontsize=6, loc="upper right")
    fig.savefig(f"figs/8b_corner_compare_{name}.pdf", bbox_inches="tight")
    plt.close(fig)

iqr = lambda v: np.subtract(*np.nanpercentile(v, [75, 25]))
for label, d in SETS.items():
    D = d["ssig"]
    print(f"{label}: global {np.round(d['glob'], 5) if d['glob'] is not None else 'n/a'}")
    for w, t0 in enumerate(d["t0"]):
        x = D[:, w]
        print(f"  t0 = {t0:+3.0f}: median (alpha, s*, sigma) = ({np.nanmedian(x[:, 0]):.3f}, {np.nanmedian(x[:, 1]):6.1f}, "
              f"{np.nanmedian(x[:, 2]):5.1f}); IQR ({iqr(x[:, 0]):.3f}, {iqr(x[:, 1]):4.1f}, {iqr(x[:, 2]):4.1f})")
    out = np.sum(~np.all([(D.reshape(-1, 3)[:, k] >= LIMS["ssig"][k][0]) & (D.reshape(-1, 3)[:, k] <= LIMS["ssig"][k][1])
                          for k in range(3)], axis=0))
    print(f"  points outside the (alpha, s*, sigma) axes: {out} of {D.shape[0] * D.shape[1]}")
