"""Stability of the (2,2,0) amplitude against start time in the CCE:0010 (2,2) strain for three fixed models,
(2,2,0) + (2,2,1) plus either (2,2,2), PP^(0) or PP^(1), with the pretrained GP noise model. Amplitudes are
referred to the strain peak (decay-corrected, C hat); median and 90% interval."""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import load_cce, pp0
from plot_config import PlotConfig

T0S = np.arange(-20.0, 60.1, 1.0)
T = 100.0
QUANTILES = (0.05, 0.5, 0.95)

wf = load_cce("0010", "strain")
K = bayrnr.GPNoise.pretrained("0010", kind="strain", kernel="GP")
w0 = pp0(wf.chif) / wf.Mf       # custom frequencies are in data units
Q0 = (2, 2, 0, 1)
BASE = [(2, 2, 0, 1), (2, 2, 1, 1)]
MODELS = {r"$+\,(2,2,2)$": BASE + [(2, 2, 2, 1)],
          r"$+\,\mathrm{PP}^{(0)}$": BASE + [(2, 2, w0.real, w0.imag)],
          r"$+\,\mathrm{PP}^{(1)}$": BASE + [(2, 2, "GDW")]}

config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
colours = [config.colors[2], config.color_lr, config.color_bounce]
for (name, modes), colour in zip(MODELS.items(), colours):
    fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
    content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
    lo, med, hi = content.amplitudes(Q0, t_ref=0.0, quantiles=QUANTILES)
    ax.fill_between(T0S, lo, hi, color=colour, alpha=0.3, lw=0)
    ax.plot(T0S, med, color=colour, label=name)

ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$|\hat{C}_{(2,2,0)}|$")
ax.set_xlim(T0S[0], T0S[-1])
ax.set_ylim(0.45, 0.71)
ax.legend(frameon=False, title=r"$(2,2,0) + (2,2,1)$", fontsize=7, title_fontsize=7, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.0)
fig.savefig("figs/5_amplitude_stability.pdf", bbox_inches="tight")
