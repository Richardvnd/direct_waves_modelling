"""Remnant recovery of the tied DW, the 17_envelopes recalibrated Gaussian and the recovery-calibrated DW.

    19_recalibrate_recovery_plot.py          (needs 19_recalibrate_recovery.py)

Columns: QNM content (2,2,n <= N). Median over runs of eps = |(dM_f / M_f, d chi_f)| against t0, training runs solid,
test runs dashed. Writes figs/19_recalibrate_recovery.png.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import core

r = core.read("19_recalibrate_recovery.pkl")
COLORS = {"tied": "#7f7f7f", "cal20": "#7b3294", "rec": "#d35400"}
LABELS = {"tied": "tied DW (0.91, 1.19, 0.008)", "cal20": "Gaussian recalibrated on mismatch (17_envelopes)",
          "rec": "tied, recalibrated on recovery ({:.3f}, {:.3f}, {:.4f})".format(*r["best"])}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, layout="constrained")
for ax, N in zip(axs, (0, 1, 2)):
    for name, color in COLORS.items():
        for sims, ls, tag in ((r["train"], "-", "train"), (r["test"], "--", "test")):
            e = np.median([r["eps"][(name, s, N)] for s in sims], 0)
            ax.plot(r["t0"], e, ls, marker="o", ms=3.5, color=color, label=f"{LABELS[name]}, {tag}")
    ax.set_yscale("log")
    ax.set_title(f"(2,2,n ≤ {N}) + DW", fontsize=11)
    ax.set_xlabel("t0 − t_peak [M_f]")
    ax.grid(alpha=0.3, which="both")
axs[0].set_ylabel("median ε = |(δM_f/M_f, δχ_f)|")
axs[0].legend(fontsize=7)
fig.suptitle(f"Remnant recovery: objective tied {-1.0749:.2f} → recalibrated {r['objective']:.2f} (train), "
             f"{r['objective_test']['tied']:.2f} → {r['objective_test']['rec']:.2f} (test)")
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "19_recalibrate_recovery.png")
fig.savefig(path, dpi=100)
print("Saved ->", path)
