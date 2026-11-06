"""The tied DW against the DW recalibrated on start times -20..0 (fast_grid.DW_VARIANTS "dwcal20"), GW250114.

    fast_grid_dwcal_plot.py      (needs fast_grid.py --dw yes and --dw dwcal20 for 220, 220+221, 220+221+222)

Columns: 220 + DW, 220 + 221 + DW, 220 + 221 + 222 + DW. Rows: M_f and chi_f (median, 90%) against t0 for the two DW
variants and IMR; ln Z of each variant relative to the tied DW's 220 + DW. Writes figs/dwcal20_fast.png.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

import fast_grid as fg

MODELS = ["220", "220+221", "220+221+222"]
VARIANTS = {"dw": ("tied DW", "#d35400", -0.2), "dwcal20": ("DW recalibrated on mismatch, t0 = -20..0", "#7b3294", 0.0),
            "dwrec": ("tied DW recalibrated on remnant recovery", "#1a9850", 0.2)}
KS = range(-20, 16)
CHI_IMR = 0.68


def summary(name, k):
    path = os.path.join(fg.OUT, name, f"t{k}.npz")
    if not os.path.exists(path):
        return None
    r = np.load(path)
    p = np.exp(r["logp"] - r["logp"].max())
    p /= p.sum()
    q = lambda x, w: [x[np.searchsorted(np.cumsum(w), c)] for c in (0.05, 0.5, 0.95)]
    return q(r["M"], p.sum(1)), q(r["chi"], p.sum(0)), logsumexp(r["logp"])


fig, axs = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey="row", layout="constrained")
ref = {k: summary("220_dw", k) for k in KS}
for col, model in enumerate(MODELS):
    for variant, (label, color, shift) in VARIANTS.items():
        rows = [(k, summary(f"{model}_{variant}", k)) for k in KS]
        rows = [(k, s) for k, s in rows if s is not None]
        k = np.array([x for x, _ in rows]) + shift
        for row, idx in ((0, 0), (1, 1)):
            q = np.array([s[idx] for _, s in rows])
            axs[row, col].errorbar(k, q[:, 1], [q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=3.5, color=color,
                                   label=label)
        axs[2, col].plot(k - shift, [s[2] - ref[x][2] for x, s in rows], "o-", ms=3.5, color=color, label=label)
    axs[0, col].axhline(fg.M_REF, color="k", ls="--", lw=0.8, label="IMR")
    axs[1, col].axhline(CHI_IMR, color="k", ls="--", lw=0.8)
    axs[2, col].axhline(0, color="k", lw=0.8)
    axs[0, col].set_title(f"{model} + DW", fontsize=11)
    axs[-1, col].set_xlabel("t0 − t_peak [t_M]")
    for ax in axs[:, col]:
        ax.axvline(0, color="0.6", lw=0.8)
        ax.grid(alpha=0.3)
axs[0, 0].set_ylabel("M_f [M☉]")
axs[1, 0].set_ylabel("χ_f")
axs[2, 0].set_ylabel("ln Z − ln Z(220 + tied DW)")
axs[2, 0].set_yscale("symlog", linthresh=10)
axs[0, 0].set_ylim(50, 100)
axs[0, 0].legend(fontsize=8)
fig.suptitle("GW250114: tied DW vs DW recalibrated on early NR start times (median, 90%)")
path = os.path.join(fg.HERE, "figs", "dwcal20_fast.png")
fig.savefig(path, dpi=100)
print("Saved ->", path)
