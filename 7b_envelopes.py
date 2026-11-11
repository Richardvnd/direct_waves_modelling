"""PP^(1) envelopes |h_PP| = exp(-beta lambda s - gamma s^2 / 2) (unit amplitude at the strain peak) for the spin-binned
calibrations of 7_spin_dependence.py (solid), against the global constants at the same spins (dashed)."""

import os

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring
from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
N_BINS = 6                                  # as 7_spin_dependence.py
WINDOWS = (-5.0, 20.0)                      # s covered by the calibration windows (0_calibration.py)

chi = np.load(os.path.join(HERE, "results", "1_calibration_data.npz"), allow_pickle=True)["chif"]
edges = np.quantile(chi, np.linspace(0, 1, N_BINS + 1))
centres = [np.median(chi[(chi >= lo) & (chi <= hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
per_bin = np.load(os.path.join(HERE, "results", "7_spin_dependence.npz"))["per_bin"]


def envelope(s, beta, gamma, c):
    lam = -light_ring(c).imag
    return np.exp(-beta * lam * s - 0.5 * gamma * s**2)


config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
s = np.linspace(-50, 50, 2001)
colours = config.colormap(np.linspace(0, 0.9, N_BINS))
ax.axvspan(*WINDOWS, color="0.92", lw=0, zorder=0)
for (alpha, beta, gamma), c, colour in zip(per_bin, centres, colours):
    ax.plot(s, envelope(s, beta, gamma, c), color=colour, label=rf"$\chi = {c:.2f}$")
    ax.plot(s, envelope(s, *bayrnr.core.GDW[1:], c), color=colour, ls="--", lw=0.7)
ax.set_xlabel(r"$t - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$|h_{\mathrm{PP}}| / |h_{\mathrm{PP}}(t_{\mathrm{peak}})|$")
ax.set_xlim(s[0], s[-1])
ax.set_ylim(0, None)
ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper right", handlelength=1.4, columnspacing=1.0)
fig.savefig("figs/7b_envelopes.pdf", bbox_inches="tight")
