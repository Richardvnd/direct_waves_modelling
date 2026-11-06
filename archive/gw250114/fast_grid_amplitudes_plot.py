"""Fig. 1 of arXiv:2509.08099 extended: amplitude consistency of 220, 221, 222 (and the DW) against start time.

    fast_grid_amplitudes_plot.py [MODEL]     (default 220+221+222; needs fast_grid_amplitudes.py)

The paper plots A_221 at t0 against the exponential decay predicted from a t0 = 6 t_M fit. Here every component is
extrapolated to the strain peak with its own envelope (fast_grid_amplitudes.py), so a component that is the same signal
at every t0 is a horizontal line, and all components and both models share one axis. Left: amplitude at t0 (the
paper's convention), right: at the peak. Bars: 50% and 90% intervals; the horizontal band is each model's 50% interval
at t0 = 0. The dashed lines and light fill are the noise-only reference (median to 90%) of fast_grid_amplitudes.py:
below it a component is not measured.
Writes figs/fig1_amplitudes_fast[_MODEL].png.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fast_grid as fg

MODEL = sys.argv[1] if len(sys.argv) > 1 else "220+221+222"
SUFFIX = "" if MODEL == "220+221+222" else "_" + MODEL
C_QNM, C_DW = "#1f4e79", "#d35400"             # as plots.py
A_SCALE = 1e-20

res = {dw: np.load(os.path.join(fg.HERE, "results", "grid_amplitudes", MODEL + ("_dw" if dw else "") + ".npz"))
       for dw in (False, True)}
names = [f"{l}{m}{n}" for l, m, n in fg.MODELS[MODEL][0]] + ["DW"]

fig, axs = plt.subplots(len(names) + 1, 2, figsize=(12, 2.6 * (len(names) + 1)), sharex=True, layout="constrained")
for dw, color, label, shift in ((False, C_QNM, MODEL, -0.15), (True, C_DW, MODEL + " + DW", 0.15)):
    r = res[dw]
    k = r["k"]
    for col, key in enumerate(("a", "peak")):
        for j, name in enumerate(names):
            if j >= r[key].shape[2]:
                continue
            ax = axs[j + 1, col]
            q = np.percentile(r[key][:, :, j], [5, 25, 50, 75, 95], axis=1) / A_SCALE
            ax.errorbar(k + shift, q[2], [q[2] - q[0], q[4] - q[2]], fmt="none", ecolor=color, lw=1)
            ax.errorbar(k + shift, q[2], [q[2] - q[1], q[3] - q[2]], fmt="none", ecolor=color, lw=2.5)
            ax.plot(k + shift, q[2], "o", ms=3.5, color=color, label=label)
            qn = np.percentile(r[key + "_noise"][:, :, j], [50, 90], axis=1) / A_SCALE
            ax.fill_between(k, qn[0], qn[1], color=color, alpha=0.10, lw=0, step="mid")
            ax.plot(k, qn[1], color=color, lw=0.9, ls="--", drawstyle="steps-mid",
                    label="noise only (median to 90%)" if dw else None)
            if key == "peak" and 0 in k:
                i0 = int(np.flatnonzero(k == 0)[0])
                ax.axhspan(q[1, i0], q[3, i0], color=color, alpha=0.12, lw=0)
    for col in range(2):
        for name, x in (("M", r["M"]), ):
            q = np.percentile(x, [5, 25, 50, 75, 95], axis=1)
            ax = axs[0, col]
            ax.errorbar(k + shift, q[2], [q[2] - q[0], q[4] - q[2]], fmt="none", ecolor=color, lw=1)
            ax.errorbar(k + shift, q[2], [q[2] - q[1], q[3] - q[2]], fmt="none", ecolor=color, lw=2.5)
            ax.plot(k + shift, q[2], "o", ms=3.5, color=color, label=label)
for col in range(2):
    axs[0, col].axhline(fg.M_REF, color="k", lw=0.8, ls="--", label="IMR")
    axs[0, col].set_ylabel(r"$M_f\ [M_\odot]$")
    axs[0, col].set_ylim(50, 100)
    for j, name in enumerate(names):
        ax = axs[j + 1, col]
        ax.set_yscale("log")
        ax.set_ylim(3e-4, 3e2)
        where = r"$t_0$" if col == 0 else "the peak"
        ax.set_ylabel(rf"$A_{{\rm {name}}}$ at {where} $[10^{{-20}}]$")
    for ax in axs[:, col]:
        ax.axvline(0, color="0.6", lw=0.8)
        ax.grid(alpha=0.3, which="major")
        ax.tick_params(which="both", top=True, right=True)
    axs[-1, col].set_xlabel(r"$t_0 - t_{\rm peak}\ [t_M]$")
axs[0, 0].legend(fontsize=8, loc="upper right")
axs[2, 0].legend(fontsize=8, loc="upper right")
axs[0, 0].set_title("amplitude at the start time (the paper's Fig. 1 convention)", fontsize=10)
axs[0, 1].set_title("extrapolated to the peak with its own envelope (flat = consistent)", fontsize=10)
fig.suptitle(f"GW250114 {MODEL} with and without the DW: amplitudes against start time\n"
             "bars 50%/90%; horizontal band: 50% at $t_0 = 0$; dashed and fill: noise only, median to 90%", fontsize=11)
path = os.path.join(fg.HERE, "figs", f"fig1_amplitudes_fast{SUFFIX}.png")
fig.savefig(path, dpi=100)
print("Saved ->", path)
