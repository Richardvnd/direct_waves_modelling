"""Corner plots of the per-run, per-window PP^(1) strain constants (0_calibration.py --per-run), coloured by remnant
spin, as (alpha, beta, gamma) and (alpha, s*, sigma). Lines: the spin-weighted (dotted) and unweighted (dashed) global
calibrations. Writes figs/3_corner_{abg,ssig}.pdf."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, TwoSlopeNorm

from plot_config import PlotConfig

SRC = "results/0_calibration_fits_strain.npz"
SPIN_NORM = plt.Normalize(0.0, 1.0)
SPIN_CMAP = ListedColormap(plt.colormaps["managua"](
    TwoSlopeNorm(vmin=-0.4, vcenter=0.69, vmax=1.0)(np.linspace(0, 1, 256))))
LIMS = {"abg": [(0.50, 0.985), (0.030, 1.16), (0.00125, 0.0210)],
        "ssig": [(0.50, 0.985), (-35.2, 1.64), (6.16, 20.4)]}
LABELS = {"abg": [r"$\alpha$", r"$\beta$", r"$\gamma$"],
          "ssig": [r"$\alpha$", r"$s_{*}\ [M]$", r"$\sigma\ [M]$"]}


def derived(p, c):
    """(alpha, s* = -beta lambda / gamma, sigma = 1 / sqrt(gamma)); nan where gamma <= 0."""
    lam = -bayrnr.kerr.omega_light_ring(2, c).imag
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(p[..., 2] > 0, p[..., 2], np.nan)
        return np.stack([p[..., 0], -p[..., 1] * lam / g, 1 / np.sqrt(g)], axis=-1)


def load(path):
    z = np.load(path)
    P = z["per_window"]
    chi = np.repeat(z["chif"][:, None], P.shape[1], axis=1)
    return dict(abg=P.reshape(-1, 3), ssig=derived(P, chi).reshape(-1, 3), chi=chi.ravel(),
                glob=np.array(z["global_fit"]), glob_unweighted=np.array(z["global_fit_unweighted"]))


d = load(SRC)
line_values = lambda g: {"abg": g, "ssig": np.array([g[0], np.nan, g[2] ** -0.5])}   # the global s* depends on spin
GLOBAL = line_values(d["glob"])
print(f"strain calibration: weighted {np.round(d['glob'], 5)}, unweighted {np.round(d['glob_unweighted'], 5)}; "
      f"{len(d['chi'])} run-windows")
LINES = {name: [(v, dict(color="k", ls="--")), (GLOBAL[name], dict(color="k", ls=":"))]
         for name, v in line_values(d["glob_unweighted"]).items()}

config = PlotConfig()
config.apply_style()

for name in ("abg", "ssig"):
    lims = LIMS[name]
    order = np.argsort(d["chi"])[::-1]   # high spin drawn first, so the sparse low-spin points stay visible
    cols = ["p0", "p1", "p2"]
    df = pd.DataFrame(d[name][order], columns=cols).assign(chi=d["chi"][order])
    grid = sns.PairGrid(df, vars=cols, corner=True, diag_sharey=False, despine=False, height=config.fig_width / 3)
    grid.map_lower(sns.scatterplot, hue=df["chi"], palette=SPIN_CMAP, hue_norm=SPIN_NORM, s=4, linewidth=0, alpha=0.9,
                   legend=False, rasterized=True)

    def diag(x, **_):
        i = cols.index(x.name)
        sns.histplot(x=x.dropna(), bins=np.linspace(*lims[i], 30), element="step", color="0.82", edgecolor="0.35",
                     linewidth=0.5, ax=plt.gca())
        for v, kw in LINES[name]:
            if np.isfinite(v[i]):
                plt.gca().axvline(v[i], lw=0.6, **kw)

    grid.map_diag(diag)
    for i, dax in enumerate(grid.diag_axes):
        for ax in (dax, grid.axes[i, i]):
            sns.despine(ax=ax, left=True)
            ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)
        dax.set_ylabel("")
    grid.figure.set_size_inches(config.fig_width, config.fig_width)
    grid.figure.subplots_adjust(hspace=0.06, wspace=0.06)
    for i in range(3):
        for j in range(i):
            ax = grid.axes[i, j]
            ax.set_ylim(*lims[i])
            ax.tick_params(top=True, right=True)
            for v, kw in LINES[name]:
                for x, line in ((v[j], ax.axvline), (v[i], ax.axhline)):
                    if np.isfinite(x):
                        line(x, lw=0.7, zorder=0, **kw)
        for j in range(i + 1):
            ax = grid.axes[i, j]
            ax.set_xlim(*lims[j])
            ax.tick_params(axis="both", labelsize=6, direction="in")
            ax.tick_params(axis="x", labelbottom=(i == 2), labelrotation=45)
            ax.set_xlabel(LABELS[name][j] if i == 2 else "")
            if i != j:
                ax.tick_params(axis="y", labelleft=(j == 0))
                ax.set_ylabel(LABELS[name][i] if j == 0 else "")
    cax = grid.axes[1, 1].inset_axes([0.6, 1.6, 1.46, 0.07])   # in the empty top-right corner
    cb = grid.figure.colorbar(plt.cm.ScalarMappable(SPIN_NORM, SPIN_CMAP), cax=cax, orientation="horizontal")
    cb.set_label(r"$\chi_f$", fontsize=8)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.5)
    grid.axes[1, 1].legend(handles=[plt.Line2D([], [], color="k", ls="--", lw=0.7, label="unweighted"),
                           plt.Line2D([], [], color="k", ls=":", lw=0.9, label="weighted")],
                           frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(1.02, 0.72), handlelength=1.6)
    X = d[name]
    inside = np.all([(X[:, c] >= lims[c][0]) & (X[:, c] <= lims[c][1]) for c in range(3)], axis=0)
    out = np.sum(np.isfinite(X).all(1) & ~inside)
    print(f"{name}: {out} of {len(X)} points outside the axes")
    grid.figure.savefig(f"figs/3_corner_{name}.pdf", bbox_inches="tight", dpi=400)
    plt.close(grid.figure)
