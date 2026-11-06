"""The light-ring and Gaussian direct-wave (GDW) models, as waveforms normalised to 1 at the (2,2) strain peak.

Time s is measured from the peak in units of M_f, and frequencies are M_f omega.
"""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import lrdw

CHIF = 0.69          # remnant spin; roughly an equal-mass, non-spinning merger

s = np.linspace(-40, 40, 1000)

# Light ring (arXiv:2610.25176): a constant frequency, so h = exp(-i w s).
h_lr = np.exp(-1j * lrdw(CHIF) * s)

# Gaussian direct wave, GDW (archive/dw_term.py): w(s) = w_p - i C s, so h = exp(-i int_0^s w) = exp(-i w_p s - C s^2 / 2).
w220 = bayrnr.kerr.omega(2, 2, 0, 1, CHIF)
w_p, C = 0.91 * w220.real + 1.19j * w220.imag, 0.008
h_gdw = np.exp(-1j * w_p * s - 0.5 * C * s**2)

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
