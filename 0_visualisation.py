"""The light-ring (LRDW) and Gaussian (GDW) direct waves as waveforms normalised to 1 at the (2,2) strain peak, against
s = (t - t_peak) / M_f."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import lrdw

CHIF = 0.69          # remnant spin; roughly an equal-mass, non-spinning merger

s = np.linspace(-40, 40, 1000)

# Light ring (arXiv:2610.25176): a constant frequency, so h = exp(-i w s).
h_lr = np.exp(-1j * lrdw(CHIF) * s)

# Gaussian direct wave, GDW (1_calibration.py): w(s) = w_p - i gamma s, with w_p = alpha m Omega_LR - i beta lambda,
# so h = exp(-i int_0^s w) = exp(-i w_p s - gamma s^2 / 2).
w_p, _ = bayrnr.core.gdw_frequency(bayrnr.parse_mode((2, 2, "GDW")), CHIF, 1.0)
gamma = bayrnr.core.GDW[2]
h_gdw = np.exp(-1j * w_p * s - 0.5 * gamma * s**2)

plt.style.use("stylesheet.mplstyle")
fig, (ax_re, ax_abs) = plt.subplots(2, 1, sharex=True, figsize=(3.4, 3.4))
for h, label in [(h_lr, "light ring"), (h_gdw, "GDW")]:
    ax_re.plot(s, h.real, label=label)
    ax_abs.semilogy(s, np.abs(h.real))
ax_re.set_ylabel(r"$\mathrm{Re}\,h$")
ax_re.set_ylim(-10, 10)
ax_abs.set_ylabel(r"$|\mathrm{Re}\,h|$")
ax_abs.set_xlabel(r"$(t - t_\mathrm{peak})/M_f$")
ax_re.set_title(rf"$\chi_f = {CHIF}$")
ax_re.legend(frameon=False)
fig.savefig("figs/0_visualisation.png", dpi=300, bbox_inches="tight")
