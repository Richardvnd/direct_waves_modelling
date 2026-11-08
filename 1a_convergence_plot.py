"""Summary of the overtone convergence test: results/1a_calibration_advanced[_N<N>].json for N = 1, 2, 3, 5, 7.

Left: the constants (A_re, B, C) found from each of the four Nelder-Mead starts against N (filled: the best start).
Right: median eps on the TEST runs at early start times, QNM only vs GDW, against N.
Writes figs/1a_convergence.png.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NS = [1, 2, 3, 5, 7]
res = {n: json.load(open(os.path.join(HERE, "results", f"1a_calibration_advanced{'' if n == 1 else f'_N{n}'}.json")))
       for n in NS}  # fmt: skip

fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
for k, (ax, lab) in enumerate(zip(axs[:3], [r"$A_{\rm re}$", r"$B$", r"$C$"])):
    for n in NS:
        fits = res[n]["fits"]
        best = min(range(len(fits)), key=lambda i: fits[i][1])
        for i, (x, f, _) in enumerate(fits):
            ax.plot(n, x[k], "o", color=f"C{i}", mfc=f"C{i}" if i == best else "none", ms=7)
    ax.axhline(res[1]["sets"]["GDWstrain"][k], color="0.5", ls="--", lw=1, label="GDWstrain")
    ax.set_xlabel("overtones N")
    ax.set_title(lab)
axs[0].legend(fontsize=8)

ax = axs[3]
test = res[1]["test"]
t0 = np.array(res[1]["t0"])
for j, (tt, ls) in enumerate([(-20, "-"), (-10, "--"), (0, ":")]):
    i = int(np.argmin(abs(t0 - tt)))
    for name, c in [("QNM only", "k"), ("GDWstrain", "C3")]:
        med = [np.median([res[n]["eps"][name][s][i] for s in test]) for n in NS]
        ax.semilogy(NS, med, ls, color=c, marker="o", label=f"{name}, $t_0$ = {tt} M")
ax.set_xlabel("overtones N")
ax.set_title(r"median $\epsilon$, test runs")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "1a_convergence.png"), dpi=200)
