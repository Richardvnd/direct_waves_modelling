"""Figure for 3_injection: best extra frequency against t0 for NR, the QNM-only signal and the QNM + DW signal."""

import sys

import matplotlib.pyplot as plt
import numpy as np

import core

SIMS = sys.argv[1:] or ["0004", "0010", "2483", "0305"]

fig, axs = plt.subplots(len(SIMS), 3, figsize=(15, 3.4 * len(SIMS)), squeeze=False)
for row, sim in zip(axs, SIMS):
    try:
        d = core.read(f"3_injection_{sim}.pkl")
    except FileNotFoundError:
        continue
    x, y = d["x"], d["y"]
    for name, color in (("NR", "k"), ("QNM", "C0"), ("QNM+DW", "C3")):
        for noisy, ls in ((False, "-"), (True, ":")):
            best, frac = [], []
            for t0 in d["t0"]:
                g = d["grids"][(name, noisy, t0)]
                k = np.argmax(g["dlogL"])
                best.append((x[k // len(y)], y[k % len(y)]))
                frac.append(g["dchi2"][k] / g["chi2_qnm"])
            best = np.array(best)
            label = f"{name}{' + noise' if noisy else ''}"
            row[0].plot(d["t0"], best[:, 0], ls, color=color, label=label)
            row[1].plot(d["t0"], best[:, 1], ls, color=color)
            row[2].plot(d["t0"], frac, ls, color=color)
    for ax, v in ((row[0], d["w_dw"].real), (row[1], -d["w_dw"].imag)):
        ax.axhline(v, color="C3", lw=0.8, ls="--")
    row[0].set_ylabel(f"{sim}\nbest Re w")
    row[1].set_ylabel("best -Im w")
    row[2].set_ylabel("fraction of chi^2 removed")
    row[0].legend(fontsize=7)
for ax in axs[-1]:
    ax.set_xlabel("t0 [M_f]")
fig.suptitle("Free damped term alongside S1 (T = 15 M_f). Dashed red: the injected light-ring frequency.")
fig.tight_layout()
fig.savefig("figs/3_injection.png", dpi=80)
