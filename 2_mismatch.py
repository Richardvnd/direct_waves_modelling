"""Mismatch against start time for SXS:BBH:0305 (2,2) news at the true remnant: overtones alone, plus the light-ring
direct wave (LRDW), and plus the Gaussian direct wave (GDWnews). Least squares (white noise), T = 100 M_f.
"""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import lrdw

SIM = "SXS:BBH:0305"
T0S = np.arange(-30.0, 30.1, 1.0)   # M_f from the strain peak
T = 100.0                           # M_f
NS = range(0, 8)                    # overtones n <= N


wf = bayrnr.load_sxs(SIM, kind="news", download=False)
Mf, chif = wf.Mf, wf.chif
w_lr = lrdw(chif) / Mf     # custom frequencies are in data units
EXTRAS = {"QNMs": [], "+ LRDW": [(2, 2, w_lr.real, w_lr.imag)], "+ GDW": [(2, 2, "GDWnews")]}
STYLES = {"QNMs": "-", "+ LRDW": "--", "+ GDW": ":"}

plt.style.use("stylesheet.mplstyle")
fig, ax = plt.subplots(figsize=(8, 4))
levels = np.arange(2, 2 * (max(NS) + 2) + 1, 2)        # free parameters: 2 per complex amplitude
cmap = plt.get_cmap("viridis", len(levels))
norm = plt.matplotlib.colors.BoundaryNorm(np.r_[levels - 1, levels[-1] + 1], len(levels))
for name, extra in EXTRAS.items():
    for N in NS:
        modes = [(2, 2, n, 1) for n in range(N + 1)] + extra
        fits = bayrnr.fit(wf, modes, t0=T0S * Mf, T=T * Mf, K=1.0, spherical_modes=[(2, 2)], num_samples=0,
                          lite=True, progress_bar=False)
        mm = [bayrnr.mismatch(f.model, f.data) for f in fits]
        ax.semilogy(T0S, mm, STYLES[name], color=cmap(norm(2 * len(modes))), lw=0.8)

for name, ls in STYLES.items():
    ax.plot([], [], ls, color="k", lw=0.8, label=name)
fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, ticks=levels, label="free parameters")
ax.set_xlabel(r"$(t_0 - t_\mathrm{peak})/M_f$")
ax.set_ylabel(r"$\mathcal{M}$")
ax.set_title(rf"{SIM}, news, $n \le {max(NS)}$")
ax.legend(frameon=False, loc="lower left")
fig.savefig("figs/2_mismatch.png", dpi=300, bbox_inches="tight")
