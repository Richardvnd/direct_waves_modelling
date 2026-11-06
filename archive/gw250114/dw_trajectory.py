"""The DW's instantaneous frequency and damping rate against the IMR 220, 221 and 222 of GW250114.

    dw_trajectory.py

The tied DW at the IMR remnant ((1+z) M_f = 68.41, chi_f = 0.68): f = 0.91 f_220 (constant), damping rate
gamma(t) = 1.19 gamma_220 + gdot t with gdot = 0.008 / M_f^2 and t from the strain peak; markers every 5 t_M from
-20 to +20. gamma < 0 (before about -12 t_M) is the rising half of the Gaussian. In M_f units: M_f Re(omega) =
2 pi f M_f and M_f gamma. Writes figs/dw_trajectory.png.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import fast_freefreq as ff
import fast_grid as fg

ff.CHI_IMR = 0.68
f, g = ff.kerr_hz([(2, 2, 0), (2, 2, 1), (2, 2, 2)])
f, g = 2 * np.pi * f * fg.T_M, g * fg.T_M          # M_f units
ks = np.arange(-20, 20.01, 0.25)
dw = np.array([ff.dw_hz(k)[:2] for k in ks]) * [2 * np.pi * fg.T_M, fg.T_M]
marks = np.arange(-20, 21, 5)

fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
ax.plot(dw[:, 0], dw[:, 1], "-", color="#d35400", lw=2, label="DW (tied)")
for k in marks:
    fk, gk, _ = ff.dw_hz(k)
    fk, gk = 2 * np.pi * fk * fg.T_M, gk * fg.T_M
    ax.plot(fk, gk, "o", color="#d35400", ms=6)
    ax.annotate(f"{k:+d}" if k else "0 (peak)", (fk, gk), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=9, color="#d35400")
for n, m in zip(range(3), "osD"):
    ax.plot(f[n], g[n], m, color="k", mfc="k" if n == 0 else "w", ms=9, mew=1.5, label=f"IMR 22{n}")
ax.axhline(0, color="0.6", lw=0.8)
ax.set_xlabel(r"$M_f\,\mathrm{Re}\,\omega$")
ax.set_ylabel(r"$M_f\,\gamma$")
ax.set_xlim(0.30, 0.56)
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
ax.set_title("GW250114", fontsize=11)
path = os.path.join(fg.HERE, "figs", "dw_trajectory.png")
fig.savefig(path, dpi=150)
print("Saved ->", path)
