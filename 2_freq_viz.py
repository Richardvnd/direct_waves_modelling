"""The (2,2,n) QNMs, the zeroth-order prompt part PP^(0) and the first-order PP^(1) as M_f f against M_f / tau as the remnant spin varies (style of
the qnmfits README QNM figure). The PP's damping rate drifts with time from the peak, so it fills an area."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from core import pp0
from plot_config import PlotConfig

CHI = np.linspace(0, 0.99, 400)
CHI_DOTS = [0.3, 0.6, 0.8, 0.9, 0.97]   # spins marked on the n = 2 branch
NS = range(3)
S_RANGE = (-30.0, 30.0)                    # t - t_peak in units of the remnant mass
ALPHA, BETA, GAMMA = bayrnr.core.GDW       # the PP is labelled "GDW" in the code


def pp(chi, s=0.0):
    """Instantaneous M_f omega of the PP at s: alpha m Omega_LR - i (beta lambda + gamma s)."""
    w = bayrnr.kerr.omega_light_ring(2, chi)
    return ALPHA * w.real + 1j * (BETA * w.imag - GAMMA * s)


def f_tau(w):
    """(M_f f, M_f / tau) of M_f omega."""
    w = np.asarray(w)
    return w.real / (2 * np.pi), -w.imag


config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))

# PP area: each spin gives a vertical segment through w_p (s = 0); colour = s. Before s = -beta lambda / gamma the PP
# grows, so the area extends to M / tau < 0.
X, Sg = np.meshgrid(CHI, np.linspace(*S_RANGE, 301))
# RdYlBu faded slightly towards white (rather than alpha, which leaves seams) so the lines stay readable
pale = plt.matplotlib.colors.ListedColormap(0.8 * plt.cm.RdYlBu(np.linspace(0, 1, 256)) + 0.2)
mesh = ax.pcolormesh(*f_tau(pp(X, Sg)), Sg, cmap=pale, vmin=S_RANGE[0], vmax=S_RANGE[1], shading="gouraud", rasterized=True)
cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
cbar.set_label(r"$\mathrm{PP}^{(1)}$: $t - t_{\mathrm{peak}}\ [M]$")
cbar.outline.set_linewidth(0.5)

# lines against spin: QNMs (labelled in a column to the left, level with their chi_f = 0 end) and omega^(0)_PP
qnm = {n: (lambda c, n=n: bayrnr.kerr.omega(2, 2, n, 1, c)) for n in NS}
for n in NS:
    ax.plot(*f_tau(qnm[n](CHI)), color="k")
    ax.text(0.042, f_tau(qnm[n](0.0))[1], f"$n={n}$", ha="right", va="center", fontsize=8)   # one column
ax.plot(*f_tau(pp0(CHI)), color="0.35", ls="--", alpha=0.5)   # faint: marks the s = 0 line of the PP^(1) area
ax.annotate(r"$\omega^{(0)}_{\mathrm{PP}}$", (0.042, f_tau(pp0(0.0))[1]), xytext=(0, 3), textcoords="offset points",
            ha="right", va="center", fontsize=8, color="0.3")   # nudged up, clear of n = 0

# the same spins marked on every line, coloured sequentially; labelled on n = 2
dot_colors = config.colormap(np.linspace(0, 0.9, len(CHI_DOTS)))
for func in [*qnm.values(), pp0]:
    for c, color in zip(CHI_DOTS, dot_colors):
        ax.plot(*f_tau(func(c)), "o", color=color, ms=2.5, mec="k", mew=0.2, zorder=5)
for c in CHI_DOTS:
    ax.annotate(rf"$\chi = {c:g}$", f_tau(qnm[2](c)), xytext=(3, 1), textcoords="offset points", ha="left",
                va="bottom", fontsize=6)

ax.set_xlabel(r"$M\,f_{22n}$")
ax.set_ylabel(r"$M/\tau_{22n}$")
ax.set_xlim(0, 0.17)
ax.set_ylim(-0.21, ax.get_ylim()[1] + 0.01)   # room for the -0.2 tick, and a little above n = 2
handles = [Line2D([], [], color="k", label=r"$(2,2,n)$")]
ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=6, handlelength=1.6)
fig.savefig("figs/2_freq_viz.pdf", bbox_inches="tight")
