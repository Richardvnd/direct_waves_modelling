"""The (2,2) QNMs, light-ring direct wave (LRDW) and Gaussian direct wave (GDW) in the complex M_f omega plane, against
remnant spin. The GDW's instantaneous frequency w_p - i C s drifts with time s from the peak, so it fills an area.
"""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import lrdw

CHI = np.linspace(0, 0.99, 400)
CHI_MARK = 0.7
S = np.linspace(0, 40, 200)                # M_f after the peak
A, B, C = bayrnr.core.GDW["GDWnews"]


def gdw(chi, s=0.0):
    """Instantaneous M_f omega of the GDW at s: A Re w_220 - i (B gamma_220 + C s)."""
    w = bayrnr.kerr.omega(2, 2, 0, 1, chi)
    return A * w.real + 1j * (B * w.imag - C * s)


plt.style.use("stylesheet.mplstyle")
fig, ax = plt.subplots(figsize=(4.5, 3.6))

# GDW area: each spin gives a vertical segment from w_p (s = 0) downwards; colour = s
X, Sg = np.meshgrid(CHI, S)
W = gdw(X, Sg)
# viridis faded towards white (rather than alpha, which leaves seams and a washed-out colourbar)
pale = plt.matplotlib.colors.ListedColormap(0.55 * plt.cm.viridis(np.linspace(0, 1, 256)) + 0.45)
mesh = ax.pcolormesh(W.real, W.imag, Sg, cmap=pale, shading="gouraud", rasterized=True)
ax.plot(gdw(CHI).real, gdw(CHI).imag, color=plt.cm.viridis(0.0), lw=1.2, label=r"GDW at peak ($s = 0$)")
fig.colorbar(mesh, ax=ax, label=r"GDW: $s = (t - t_\mathrm{peak})/M_f$", pad=0.02)

# QNM overtones and LRDW: lines against spin
for n in range(3):
    w = bayrnr.kerr.omega(2, 2, n, 1, CHI)
    ax.plot(w.real, w.imag, color="k", lw=0.8, alpha=1 - 0.3 * n)
    ax.annotate(f"$n={n}$", (w.real[0], w.imag[0]), xytext=(-3, 0), textcoords="offset points", ha="right",
                va="center", fontsize=7)
ax.plot(lrdw(CHI).real, lrdw(CHI).imag, color="C3", lw=1.2, ls="--", label="LRDW")

# markers at CHI_MARK on (220), LRDW and GDW(s = 0)
for chi in [CHI_MARK]:
    pts = [bayrnr.kerr.omega(2, 2, 0, 1, chi), lrdw(chi), gdw(chi)]
    ax.plot([p.real for p in pts], [p.imag for p in pts], ":", color="0.6", lw=0.5)
    ax.plot([p.real for p in pts], [p.imag for p in pts], "o", color="k", ms=2)
    ax.annotate(rf"$\chi_f = {chi:g}$", (pts[0].real, pts[0].imag), xytext=(-4, 4), textcoords="offset points",
                ha="right", fontsize=7)

ax.set_xlabel(r"$M_f\,\mathrm{Re}\,\omega$")
ax.set_ylabel(r"$M_f\,\mathrm{Im}\,\omega$")
ax.set_xlim(0.2, 0.95)
ax.set_title(r"$\ell = m = 2$ QNMs (black, $n = 0$--$2$)")
ax.legend(frameon=False, loc="lower right", fontsize=7)
fig.savefig("figs/0a_freq_viz.png", dpi=300, bbox_inches="tight")
