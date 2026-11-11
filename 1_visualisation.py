"""The (2,2,0) QNM and the Gaussian direct wave (GDW) as |Re h|, both normalised to 1 at the (2,2) strain peak."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import abs_real
from plot_config import PlotConfig

CHIF = 0.7          # remnant spin; roughly an equal-mass, non-spinning merger

config = PlotConfig()
config.apply_style()

t = np.linspace(-50, 50, 20001)       # t - t_peak, in units of the remnant mass

# (2,2,0) QNM: h = exp(-i w t)
h_qnm = np.exp(-1j * bayrnr.kerr.omega(2, 2, 0, 1, CHIF) * t)

# GDW (1_calibration.py): w(t) = w_p - i gamma t, with w_p = alpha m Omega_LR - i beta lambda,
# so h = exp(-i int_0^t w) = exp(-i w_p t - gamma t^2 / 2).
w_p, _ = bayrnr.core.gdw_frequency(bayrnr.parse_mode((2, 2, "GDW")), CHIF, 1.0)
h_gdw = np.exp(-1j * w_p * t - 0.5 * bayrnr.core.GDW[2] * t**2)

fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
ax.semilogy(t, abs_real(h_qnm), color=config.colors[0], label=r"$(2,2,0)$")
ax.semilogy(t, abs_real(h_gdw), color=config.color_bounce, label=r"$\mathrm{PP}^{(1)}$")
ax.set_xlabel(r"$t - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$|\mathrm{Re}\,h|$")
ax.set_xlim(t[0], t[-1])
ax.set_ylim(1e-4, 55)
ax.legend(frameon=False, loc="upper right")
fig.savefig("figs/1_visualisation.pdf", bbox_inches="tight")
