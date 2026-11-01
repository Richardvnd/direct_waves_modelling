"""Figures for 4_mismatch_remnant: mismatch against t0, and remnant error against t0, with and without the DW term."""

import sys

import matplotlib.pyplot as plt
import numpy as np

import core

SIMS = sys.argv[1:] or ["0001", "0004", "0010", "0305", "2483", "0201"]

fig, axs = plt.subplots(2, len(SIMS), figsize=(4 * len(SIMS), 7), squeeze=False)
for j, sim in enumerate(SIMS):
    try:
        d = core.read(f"4_mismatch_remnant_{sim}.pkl")
    except FileNotFoundError:
        continue
    ax = axs[0, j]
    for N in (1, 3, 5, 7):
        l, = ax.semilogy(d["t0"], d["mm"][("none", N)], label=f"n<={N}")
        ax.semilogy(d["t0"], d["mm"][("LR", N)], "--", color=l.get_color())
        ax.semilogy(d["t0"], d["mm"][("horizon", N)], ":", color=l.get_color())
    ax.set_title(f"{sim} (chi_f={d['chif']:.2f})")
    ax.set_xlabel("t0 [M_f]")
    ax = axs[1, j]
    for N in (1, 2, 3, 5, 7):
        if ("none", N) not in d["remnant"]:
            continue
        for name, ls in (("none", "-"), ("LR", "--")):
            r = d["remnant"][(name, N)]
            eps = np.hypot(r[:, 1], r[:, 2])
            ax.semilogy(r[:, 0], eps, ls, color=f"C{[1, 2, 3, 5, 7].index(N)}", label=f"n<={N}" if name == "none" else None)
    ax.set_xlabel("t0 [M_f]")
axs[0, 0].set_ylabel("mismatch (solid: QNMs; dashed: + LR DW; dotted: + horizon DW)")
axs[1, 0].set_ylabel("eps = |(dM/M, dchi)| (solid: QNMs; dashed: + LR DW)")
axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figs/4_mismatch_remnant.png", dpi=80)
