"""The (2,2,n) QNMs, DW (gamma = 0) and DW as M_f f against M_f / tau over remnant spin. The DW's damping rate drifts
with time from the peak, so it fills an area, coloured by t - t_peak."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from core import TAG, dw0
from plot_config import PlotConfig

CHI = np.linspace(0, 0.99, 400)
CHI_DOTS = [0.3, 0.6, 0.8, 0.9, 0.97]   # spins marked on each line
NS = range(3)
S_RANGE = (-30.0, 30.0)                 # t - t_peak [M_f]
GAMMA = bayrnr.core.GDW[2]


def dw(chi, s=0.0):
    """Instantaneous M_f omega of the DW at s: alpha m Omega_LR - i (beta lambda + gamma s)."""
    return dw0(chi) - 1j * GAMMA * s


def f_tau(w):
    """(M_f f, M_f / tau) of M_f omega."""
    w = np.asarray(w)
    return w.real / (2 * np.pi), -w.imag


config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))

# DW area; before s = -beta lambda / gamma the DW grows, so the area extends to M / tau < 0
X, Sg = np.meshgrid(CHI, np.linspace(*S_RANGE, 301))
# RdYlBu faded towards white (alpha would leave seams)
pale = plt.matplotlib.colors.ListedColormap(0.8 * plt.cm.RdYlBu(np.linspace(0, 1, 256)) + 0.2)
mesh = ax.pcolormesh(*f_tau(dw(X, Sg)), Sg, cmap=pale, vmin=S_RANGE[0], vmax=S_RANGE[1], shading="gouraud",
                     rasterized=True)
cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
cbar.set_label(r"$\mathrm{DW}$: $t - t_{\mathrm{peak}}\ [M_f]$")
cbar.outline.set_linewidth(0.5)

# QNMs, labelled at their chi = 0 end, and DW (gamma = 0)
qnm = {n: (lambda c, n=n: bayrnr.kerr.omega(2, 2, n, 1, c)) for n in NS}
for n in NS:
    ax.plot(*f_tau(qnm[n](CHI)), color="k")
    ax.text(0.042, f_tau(qnm[n](0.0))[1], f"$n={n}$", ha="right", va="center", fontsize=8)
ax.plot(*f_tau(dw0(CHI)), color="0.35", ls="--", alpha=0.5)

# spins marked on every line, labelled on n = 2
dot_colors = config.colormap(np.linspace(0, 0.9, len(CHI_DOTS)))
for func in [*qnm.values(), dw0]:
    for c, color in zip(CHI_DOTS, dot_colors):
        ax.plot(*f_tau(func(c)), "o", color=color, ms=2.5, mec="k", mew=0.2, zorder=5)
for c in CHI_DOTS:
    ax.annotate(rf"$\chi = {c:g}$", f_tau(qnm[2](c)), xytext=(3, 1), textcoords="offset points", ha="left",
                va="bottom", fontsize=6)

ax.set_xlabel(r"$M_f f$")
ax.set_ylabel(r"$M_f/\tau$")
ax.set_xlim(0, 0.17)
ax.set_ylim(f_tau(dw(X, Sg))[1].min() - 0.01, ax.get_ylim()[1] + 0.01)
handles = [Line2D([], [], color="k", label=r"$(2,2,n)$")]
ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=6, handlelength=1.6)
fig.savefig(f"figs/2_freq_viz{TAG}.pdf", bbox_inches="tight")
