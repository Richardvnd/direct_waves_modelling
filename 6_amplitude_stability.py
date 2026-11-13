"""Stability of the (2,2,0) amplitude against start time in the CCE:0001 (2,2) news (by default; variant.py) for three fixed models,
(2,2,0) + (2,2,1) + (3,2,0) plus either (2,2,2), PP^(0) or PP^(1), with the pretrained white-noise (WN) model. (3,2,0) mixes into
the (2,2) spherical mode; without it |C220| beats at the (2,2,0)-(3,2,0) difference frequency. PP constants:
bayrnr.core.GDW. Amplitudes are referred to the strain peak (decay-corrected, C hat); median and 90% interval."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import load_cce, pp0
from plot_config import PlotConfig

from variant import NOISE, SIM, TAG   # CCE:0001, WN noise; PP_SIM, PP_NOISE overrides (variant.py)
T0S = np.arange(-20.0, 40.1, 1.0)
T = 100.0
QUANTILES = (0.05, 0.5, 0.95)

wf = load_cce(SIM, "news")
K = bayrnr.GPNoise.pretrained(SIM, kind="news", kernel=NOISE)
w0 = pp0(wf.chif) / wf.Mf       # custom frequencies are in data units
Q0 = (2, 2, 0, 1)
BASE = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)]
MODELS = {r"$+\,(2,2,2)$": BASE + [(2, 2, 2, 1)],
          r"$+\,\mathrm{PP}^{(0)}$": BASE + [(2, 2, w0.real, w0.imag)],
          r"$+\,\mathrm{PP}^{(1)}$": BASE + [(2, 2, "GDW")]}

config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
colours = [config.colors[2], config.color_lr, config.color_bounce]
meds = {}
for (name, modes), colour in zip(MODELS.items(), colours):
    fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
    content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
    lo, med, hi = content.amplitudes(Q0, t_ref=0.0, quantiles=QUANTILES)
    ax.fill_between(T0S, lo, hi, color=colour, alpha=0.3, lw=0)
    ax.plot(T0S, med, color=colour, label=name)
    meds[name] = med
    print(name, " ".join(f"t0={t:+.0f}: {m:.3f} [{l:.3f}, {h:.3f}]" for t, l, m, h in zip(T0S, lo, med, hi)
                         if t in (-20, -10, 0, 10, 20, 40)))

pp0_med = meds[r"$+\,\mathrm{PP}^{(0)}$"]
ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$|\hat{C}_{(2,2,0)}|$")
ax.set_xlim(T0S[0], T0S[-1])
legend = ax.legend(frameon=False, title=r"$(2,2,0) + (2,2,1) + (3,2,0)$", fontsize=7, title_fontsize=7,
                   handlelength=1.4, loc="upper center", ncol=3, columnspacing=1.0, borderaxespad=0.3)
# y from 0.25, with the top raised just enough that the curves stay below the legend
fig.canvas.draw()
frac = legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.03   # axes fraction below the legend
y_lo, y_data = 0.25, max(np.nanmax(m[T0S <= 40]) for m in meds.values())
ax.set_ylim(y_lo, y_lo + (y_data - y_lo) / frac)
fig.savefig(f"figs/6_amplitude_stability{TAG}.pdf", bbox_inches="tight")
