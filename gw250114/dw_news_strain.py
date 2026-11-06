"""The DW in news and in strain at the IMR remnant of GW250114 (chi_f = 0.68), against time from the strain peak.

    dw_news_strain.py

  news     the tied DW as calibrated on the news, exp[-i 0.91 Re(w_220) s - 1.19 gamma_220 s - 0.008 s^2 / 2]
  strain   the dw_h variant (fast_grid.DW_VARIANTS), the tied form refitted to the integral of the news DW
  strain, recalibrated   the dwrec_h variant: the tied form recalibrated for remnant recovery on the strain
                         (19_recalibrate_recovery.py strain)
Real part and modulus, each normalised to its peak modulus. Prints the mismatch between the news DW and the numerical
derivative of the strain DW on s = -20..30. Writes figs/dw_news_strain.png.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import fast_freefreq as ff
import fast_grid as fg

ff.CHI_IMR = 0.68
f, g = ff.kerr_hz([(2, 2, 0)])
w, gam = 2 * np.pi * f[0] * fg.T_M, g[0] * fg.T_M          # M_f units
s = np.arange(-40.0, 40.0 + 1e-9, 0.01)


def dw(variant):
    a, b, c, d = fg.DW_VARIANTS[variant]
    return np.exp(-1j * a * w * s - (b * gam + c) * s - 0.5 * d * s**2)


news, strain, rec = dw("dw"), dw("dw_h"), dw("dwrec_h")
fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
for label, x, color, lw in (("news DW (calibrated)", news, "#d35400", 2.2), ("strain DW", strain, "#1f77b4", 1.6),
                            ("strain DW (recalibrated)", rec, "#1a9850", 1.6)):
    x = x / np.abs(x).max()
    ax.plot(s, x.real, "-", color=color, lw=lw, label=label)
    ax.plot(s, np.abs(x), "-", color=color, lw=0.8, alpha=0.7)
ax.set_xlim(-30, 30)
ax.set_xlabel(r"$t - t_\mathrm{peak}\ [M_f]$")
ax.set_ylabel("Re and |·| (normalised to peak)")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
ax.set_title("GW250114", fontsize=11)
path = os.path.join(fg.HERE, "figs", "dw_news_strain.png")
fig.savefig(path, dpi=150)
print("Saved ->", path)
dh = np.gradient(strain, s)
win = (s >= -20) & (s <= 30)
mm = 1 - abs(np.vdot(dh[win], news[win])) / np.linalg.norm(dh[win]) / np.linalg.norm(news[win])
print(f"mismatch(d/dt strain DW, news DW) on s = -20..30: {mm:.1e}")
