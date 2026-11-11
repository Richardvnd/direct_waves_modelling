"""Mismatch against start time for the SXS:BBH:0305 (2,2) strain at the true remnant: overtones alone, plus the zeroth-order
prompt part PP^(0) (a damped sinusoid at omega^(0)_PP), and plus the first-order PP^(1) ("GDW" in the code)."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import pp0
from plot_config import PlotConfig

SIM = "SXS:BBH:0305"
T0S = np.arange(-30.0, 30.1, 1.0)   # remnant masses from the strain peak
T = 100.0                           # M_f
NS = range(0, 8)                    # overtones n <= N


wf = bayrnr.load_sxs(SIM, kind="strain", download=False)

Mf, chif = wf.Mf, wf.chif
w0 = pp0(chif) / Mf       # custom frequencies are in data units
EXTRAS = {"QNM only": [], r"+ $\mathrm{PP}^{(0)}$": [(2, 2, w0.real, w0.imag)], r"+ $\mathrm{PP}^{(1)}$": [(2, 2, "GDW")]}
STYLES = dict(zip(EXTRAS, ["-", "--", ":"]))

config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
levels = np.arange(2, 2 * (max(NS) + 2) + 1, 2)        # free parameters: 2 per complex amplitude
cmap = config.colormap.resampled(len(levels))
norm = plt.matplotlib.colors.BoundaryNorm(np.r_[levels - 1, levels[-1] + 1], len(levels))
for name, extra in EXTRAS.items():
    for N in NS:
        modes = [(2, 2, n, 1) for n in range(N + 1)] + extra
        fits = bayrnr.fit(wf, modes, t0=T0S * Mf, T=T * Mf, K=1.0, spherical_modes=[(2, 2)], num_samples=0,
                          lite=True, progress_bar=False)
        mm = [bayrnr.mismatch(f.model, f.data) for f in fits]
        ax.semilogy(T0S, mm, STYLES[name], color=cmap(norm(2 * len(modes))))

for name, ls in STYLES.items():
    ax.plot([], [], ls, color="k", label=name)
cbar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, ticks=levels, label=r"\# free parameters", pad=0.02)
cbar.outline.set_linewidth(0.5)
ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$\mathcal{M}$")
ax.set_xlim(T0S[0], T0S[-1])
ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.8, borderaxespad=0.3, labelspacing=0.3)
fig.savefig("figs/3_mismatch.pdf", bbox_inches="tight")
