"""|C_220| against start time for (2,2,0) + (2,2,1) + (3,2,0) plus (2,2,2), DW (gamma = 0) or DW (median and 90%
interval, referred to the strain peak). --T10 also fits T = 10 M windows (dashed), to
figs/6_amplitude_stability_T10{TAG}.pdf."""

import sys

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import KIND, NOISE, SIM, TAG, dw0, load_cce
from plot_config import PlotConfig

T0S = np.arange(-20.0, 40.1, 1.0)
T = 100.0
WINDOWS = {100.0: "-", 10.0: "--"} if "--T10" in sys.argv else {T: "-"}   # window length [M] -> line style
QUANTILES = (0.05, 0.5, 0.95)

wf = load_cce(SIM, KIND)
K = bayrnr.GPNoise.pretrained(SIM, kind=KIND, kernel=NOISE)
w0 = dw0(wf.chif) / wf.Mf       # custom frequencies are in data units
Q0 = (2, 2, 0, 1)
BASE = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)]
MODELS = {r"$+\,(2,2,2)$": BASE + [(2, 2, 2, 1)],
          r"$+\,\mathrm{DW}\,(\gamma = 0)$": BASE + [(2, 2, w0.real, w0.imag)],
          r"$+\,\mathrm{DW}$": BASE + [(2, 2, "GDW")]}

config = PlotConfig()
config.apply_style()
fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
colours = [config.colors[2], config.color_lr, config.color_dw]
meds = {}
for (name, modes), colour in zip(MODELS.items(), colours):
    for window, ls in WINDOWS.items():
        fits = bayrnr.fit(wf, modes, t0=T0S, T=window, K=K, spherical_modes=[(2, 2)], progress_bar=False)
        content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
        lo, med, hi = content.amplitudes(Q0, t_ref=0.0, quantiles=QUANTILES)
        ax.fill_between(T0S, lo, hi, color=colour, alpha=0.3 if window == T else 0.15, lw=0)
        ax.plot(T0S, med, ls, color=colour, label=name if window == T else None)
        meds[name, window] = med
        print(f"{name} T={window:g}", " ".join(f"t0={t:+.0f}: {m:.3f} [{l:.3f}, {h:.3f}]"
                                            for t, l, m, h in zip(T0S, lo, med, hi) if t in (-20, -10, 0, 10, 20, 40)))

ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
ax.set_ylabel(r"$|\hat{C}_{(2,2,0)}|$")
ax.set_xlim(T0S[0], T0S[-1])
handles, labels = ax.get_legend_handles_labels()
if len(WINDOWS) > 1:   # second legend row: line-style key for the window lengths (legend fills column by column)
    keys = [plt.Line2D([], [], ls=ls, color="0.4") for ls in WINDOWS.values()] + [plt.Line2D([], [], ls="none")]
    names = [rf"$T = {w:g}\,M$" for w in WINDOWS] + [""]
    handles = [h for pair in zip(handles, keys) for h in pair]
    labels = [l for pair in zip(labels, names) for l in pair]
legend = ax.legend(handles, labels, frameon=False, title=r"$(2,2,0) + (2,2,1) + (3,2,0)$", fontsize=7,
                   title_fontsize=7, handlelength=1.4, loc="upper center", ncol=3, columnspacing=1.0,
                   borderaxespad=0.3)
# y from 0.25, with the top raised just enough that the curves stay below the legend
fig.canvas.draw()
frac = legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.03
y_lo, y_data = 0.25, max(np.nanmax(m[T0S <= 40]) for m in meds.values())
ax.set_ylim(y_lo, y_lo + (y_data - y_lo) / frac)
fig.savefig(f"figs/6_amplitude_stability{'_T10' if len(WINDOWS) > 1 else ''}{TAG}.pdf", bbox_inches="tight")
