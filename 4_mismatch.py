"""Mismatch against start time for (2,2,n <= N) + (3,2,0) fits of the (2,2) mode, alone and with DW (gamma = 0) or DW.
The grey band is the Lev5 - Lev4 numerical error after time and phase alignment (core.aligned_lower)."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import KIND, SIM, TAG, aligned_lower, dw0, load_cce
from plot_config import PlotConfig

T0S = np.arange(-30.0, 30.1, 1.0)   # t0 - t_peak [M]
T = 100.0                           # M
NS = range(0, 8)                    # overtones n <= N
MIX = (3, 2, 0, 1)

wf = load_cce(SIM, KIND)
wf4 = load_cce(SIM, KIND, lev=4)
Mf, chif = wf.Mf, wf.chif
w0 = dw0(chif) / Mf       # custom frequencies are in data units
EXTRAS = {"QNM only": [], r"+ $\mathrm{DW}\,(\gamma = 0)$": [(2, 2, w0.real, w0.imag)],
          r"+ $\mathrm{DW}$": [(2, 2, "GDW")]}
STYLES = dict(zip(EXTRAS, ["-", "--", ":"]))

# numerical error: aligned Lev4 against Lev5 over each window
t, h5 = wf.times, np.asarray(wf[(2, 2)])
h4, dt_align, phi_align = aligned_lower(wf, wf4)
print(f"Lev4 aligned to Lev5: dt = {dt_align:.5f} M, phase = {phi_align:.2e} rad")
nr_err = np.array([bayrnr.mismatch(h5[w], h4[w]) for w in ((t >= t0) & (t < t0 + T) for t0 in T0S)])

config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
levels = np.arange(4, 2 * (max(NS) + 3) + 1, 2)   # free parameters: 2 per complex amplitude
cmap = config.colormap.resampled(len(levels))
norm = plt.matplotlib.colors.BoundaryNorm(np.r_[levels - 1, levels[-1] + 1], len(levels))
curves = {}
for name, extra in EXTRAS.items():
    for N in NS:
        modes = [(2, 2, n, 1) for n in range(N + 1)] + extra + [MIX]
        fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=1.0, spherical_modes=[(2, 2)], num_samples=0,
                          lite=True, progress_bar=False)
        curves[name, N] = np.array([bayrnr.mismatch(f.model, f.data) for f in fits])
        ax.semilogy(T0S, curves[name, N], STYLES[name], color=cmap(norm(2 * len(modes))))

ymin = ax.get_ylim()[0]
ax.fill_between(T0S, ymin, nr_err, color="0.6", alpha=0.35, lw=0, zorder=0)
ax.set_ylim(bottom=ymin)
for name, ls in STYLES.items():
    ax.plot([], [], ls, color="k", label=name)
cbar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, ticks=levels, label=r"\# free parameters", pad=0.02)
cbar.outline.set_linewidth(0.5)
ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$\mathcal{M}$")
ax.set_xlim(T0S[0], T0S[-1])
legend = ax.legend(frameon=False, loc="upper right", fontsize=6.5, handlelength=1.7, borderaxespad=0.4,
                   labelspacing=0.35)
# raise the top of the y axis just enough that the curves stay below the legend
fig.canvas.draw()
box = legend.get_window_extent().transformed(ax.transAxes.inverted())
x_lo = ax.transData.inverted().transform(ax.transAxes.transform((box.x0, 0)))[0]
under = max(np.nanmax(c[T0S >= x_lo]) for c in curves.values())
lo, frac = np.log10(ax.get_ylim()[0]), box.y0 - 0.03
ax.set_ylim(top=10 ** (lo + (np.log10(under) - lo) / frac))
ax.yaxis.set_major_locator(plt.matplotlib.ticker.FixedLocator(10.0 ** np.arange(-10, 1, 2)))
fig.savefig(f"figs/4_mismatch{TAG}.pdf", bbox_inches="tight")

print(f"chi_f = {chif:.4f}, M_f = {Mf:.4f}, DW constants = {bayrnr.core.GDW}")
for t0 in (-20, -10, 0, 10, 20):
    i = int(np.argmin(np.abs(T0S - t0)))
    print(f"t0 = {t0:+3d}: NR error {nr_err[i]:.1e}; N = 7: QNM {curves['QNM only', 7][i]:.1e}, "
          f"DW {curves[list(EXTRAS)[2], 7][i]:.1e}")
