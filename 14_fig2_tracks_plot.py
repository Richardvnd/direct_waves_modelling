"""arXiv:2610.25176 Fig. 2 without the light-ring scaling, for the ten runs of 14_fig2_tracks.py, and the tied Gaussian.

(a) the NR direct-wave tracks in the complex plane, with SXS:BBH:0305 copied to the right and marked in time as in
Fig. 2; (b) the tied Gaussian w_p - i GDOT s and (c) the tied Gaussian after the same filter, both over each NR
track's time span. Writes figs/14_fig2_tracks.png and prints how far the model sits from each track.
"""

import matplotlib.pyplot as plt
import numpy as np

import core
from plot_config import PlotConfig

REF, REF_SHIFT, REF_TIMES = "SXS:BBH:0305", 0.3, (-10, -5, 0, 5, 10, 15)

data = core.read("14_fig2_tracks.pkl")
config = PlotConfig()
config.apply_style()
cmap, norm = plt.colormaps["managua"], plt.Normalize(0, 1)

fig, axs = plt.subplots(1, 3, figsize=(config.fig_width_2, 0.42 * config.fig_width_2), sharey=True,
                        gridspec_kw=dict(wspace=0.06))
for d in sorted(data.values(), key=lambda d: d["chif"]):
    c = cmap(norm(d["chif"]))
    for ax in axs:
        ax.plot(d["omega"].real, -d["omega"].imag, color=c, lw=1.0)
    axs[1].plot(d["model"].real, -d["model"].imag, color=c, lw=0.9, ls="--")
    axs[2].plot(d["model_filt"].real, -d["model_filt"].imag, color=c, lw=0.9, ls="--")

ref = data[REF]
axs[0].plot(ref["omega"].real + REF_SHIFT, -ref["omega"].imag, color="0.5", lw=0.8)
for tm in REF_TIMES:
    i = np.argmin(np.abs(ref["t"] - tm))
    if abs(ref["t"][i] - tm) < 0.5:
        x, y = ref["omega"][i].real + REF_SHIFT, -ref["omega"][i].imag
        axs[0].plot(x, y, "D", color="0.5", ms=2.5)
        axs[0].annotate(rf"${tm:+d}M_f$" if tm else r"$0$", (x, y), xytext=(4, -1), textcoords="offset points",
                        fontsize=6, color="0.4", va="center")
axs[0].text(ref["omega"][-1].real + REF_SHIFT, -ref["omega"][-1].imag + 0.012, REF.replace("SXS:", ""), fontsize=6,
            color="0.4", ha="center")

for ax, title in zip(axs, ("NR", r"NR vs.\ tied Gaussian", r"NR vs.\ filtered tied Gaussian")):
    ax.set_xlabel(r"$M_f\,\mathrm{Re}\,\omega_\mathrm{res}$")
    ax.set_title(title)
    ax.set_xlim(0.2, 0.85)
axs[0].set_ylim(0, 0.36)
axs[0].set_ylabel(r"$-M_f\,\mathrm{Im}\,\omega_\mathrm{res}$")
axs[1].plot([], [], "k-", lw=1.0, label="NR")
axs[1].plot([], [], "k--", lw=0.9, label="tied Gaussian")
axs[2].plot([], [], "k-", lw=1.0, label="NR")
axs[2].plot([], [], "k--", lw=0.9, label="tied Gaussian, filtered")
for ax in axs[1:]:
    ax.legend(loc="upper left", fontsize=6, handlelength=2.2)
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label=r"$\chi_f$", pad=0.01, fraction=0.03)
fig.savefig("figs/14_fig2_tracks.png")
print("Saved -> figs/14_fig2_tracks.png\n")

print(f"{'sim':>13} {'chi_f':>5} | {'<Re w> NR':>9} {'model':>6} {'diff':>6} | {'-Im w(0) NR':>11} {'model':>6} | "
      f"{'d(-Im w)/ds NR':>14} {'model':>6} | {'<Re w> filtered model':>21} {'diff':>6}")
for sim, d in sorted(data.items(), key=lambda kv: kv[1]["chif"]):
    w, wm, t = d["omega"], d["model"], d["t"]
    i0 = np.argmin(np.abs(t))
    im0 = f"{-w[i0].imag:11.3f}" if abs(t[i0]) < 0.5 else f"{'-':>11}"
    print(f"{sim[4:]:>13} {d['chif']:5.2f} | {w.real.mean():9.3f} {wm.real.mean():6.3f} "
          f"{(wm.real.mean() / w.real.mean() - 1) * 100:+5.1f}% | {im0} {-wm[i0].imag:6.3f} | "
          f"{np.polyfit(t, -w.imag, 1)[0]:14.4f} {0.008:6.3f} | {d['model_filt'].real.mean():21.3f} "
          f"{(d['model_filt'].real.mean() / w.real.mean() - 1) * 100:+5.1f}%")
