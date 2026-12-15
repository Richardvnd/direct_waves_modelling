"""Fig. 1: the DW and the QNMs in the (2,2) mode from one fit of (2,2,0) + (2,2,1) + (3,2,0) + PP^(1) at t0 = T0, each
term extended back from the fit window as |Re| (dotted before T_SOLID)."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from bayrnr.content import PALETTE
from core import KIND, NOISE, SIM, TAG, abs_real, load_cce
from plot_config import PlotConfig

T0, T, T_SOLID = -15.0, 100.0, -15.0
MODES = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1), (2, 2, "GDW")]
H = {"news": r"\mathcal{N}_{22}", "strain": "h_{22}"}[KIND]

wf = load_cce(SIM, KIND)
K = bayrnr.GPNoise.pretrained(SIM, kind=KIND, kernel=NOISE)
t = np.linspace(-30, 50, 16001)       # t - t_peak, data units


def terms(modes):
    """Each fitted term (mu C times its time dependence) on t, from one fit of `modes` at T0."""
    fit = bayrnr.fit(wf, modes, t0=T0, T=T, K=K, spherical_modes=[(2, 2)], num_samples=0, progress_bar=False)
    C = fit.amplitudes_at("peak", samples=False) * fit.terms.mu[0]     # referred to the strain peak, mixed into (2,2)
    c = bayrnr.core.gdw_rate(fit.terms)
    print(fit.mode_names, np.abs(C))
    return [C[p] * np.exp(-1j * fit.terms.omega[p] * t - c[p] * t**2 / 2) for p in range(len(modes))]


term = terms(MODES)

config = PlotConfig()
config.apply_style()
h = np.asarray(wf[(2, 2)])
nr = np.interp(t, wf.times, h.real) + 1j * np.interp(t, wf.times, h.imag)
solid = t >= T_SOLID


def curve(ax, y, colour, **kw):
    """|Re y| on a log axis, solid from T_SOLID and dotted before."""
    ax.semilogy(t[solid], abs_real(y)[solid], color=colour, **kw)
    ax.semilogy(t[~solid], abs_real(y)[~solid], color=colour, ls=(0, (1, 3)), **kw)


fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
ax.semilogy(t, abs_real(nr), color="k", alpha=0.3, lw=2.0)
for y in term[:3]:
    curve(ax, y, PALETTE[0], alpha=0.1)
curve(ax, sum(term), "k", lw=0.7)
curve(ax, term[3], config.color_dw)
ax.set_xlabel(r"$t - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(rf"$|\mathrm{{Re}}\,{H}|$")
ax.set_xlim(t[0], t[-1])
ax.set_ylim(1e-5, 10)
line = lambda **kw: plt.Line2D([], [], **kw)
ax.legend([line(color="k", lw=0.7), line(color=PALETTE[0], alpha=0.1), line(color=config.color_dw),
           line(ls="none"), line(ls="none"), line(color="k", alpha=0.3, lw=2.0)],
          ["Model", "QNMs", r"$\mathrm{DW}$", "", "", "NR"], ncol=2, frameon=False, loc="lower left", fontsize=7)
fig.savefig(f"figs/1_visualisation{TAG}.pdf", bbox_inches="tight")

