"""Figure for 16_freefreq_0305: the free mode's frequency against start time, with and without the DW (cf. Fig. 2 of
arXiv:2509.08099). Top: the (Re w, -Im w) plane, one point per t0, coloured by t0. Bottom: fractional deviation from
the Kerr (2,2,0) value against t0. The posteriors are ~1e-5 wide (NR error), far smaller than the markers.
"""

import matplotlib.pyplot as plt
import numpy as np

import core

MODELS = {"free": ("one free mode", "o", "C0"), "free+DW": ("one free mode + tied Gaussian DW", "s", "C3")}

d = core.read("16_freefreq_0305.pkl")
w220, t0s = d["w220"], d["t0"]
norm = plt.Normalize(t0s.min(), t0s.max())
fig = plt.figure(figsize=(11, 8.5), layout="constrained")
top = [fig.add_subplot(2, 2, k + 1) for k in range(2)]
bottom = [fig.add_subplot(2, 2, k + 3) for k in range(2)]
for ax, (name, (label, marker, _)) in zip(top, MODELS.items()):
    m = np.array([d["post"][(name, t0)]["mean"] for t0 in t0s])
    ax.plot(m[:, 0], m[:, 1], color="0.7", lw=0.8, zorder=1)
    sc = ax.scatter(m[:, 0], m[:, 1], c=t0s, cmap="viridis", norm=norm, marker=marker, s=40, zorder=2)
    ax.plot(w220.real, -w220.imag, "k*", ms=14, zorder=3, label="Kerr (2,2,0)")
    for t0, (x, y) in zip(t0s, m):
        if t0 in (-20, -10, 0):
            ax.annotate(f"{t0:+.0f}", (x, y), textcoords="offset points", xytext=(7, -12 if t0 == 0 else -3),
                        fontsize=8)
    ax.set_title(label)
    ax.set_xlabel("Re ω [1/M_f]")
    ax.set_xlim(0.52, 0.537)
    ax.set_ylim(0.03, 0.085)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
top[0].set_ylabel("−Im ω [1/M_f]")
fig.colorbar(sc, ax=top, label="t0 [M_f after the strain peak]")
for name, (label, marker, color) in MODELS.items():
    m = np.array([d["post"][(name, t0)]["mean"] for t0 in t0s])
    bottom[0].plot(t0s, m[:, 0] / w220.real - 1, marker=marker, color=color, ms=4, label=label)
    bottom[1].plot(t0s, m[:, 1] / -w220.imag - 1, marker=marker, color=color, ms=4, label=label)
for ax, title in zip(bottom, ("frequency: Re ω / Re ω_220 − 1", "damping: Im ω / Im ω_220 − 1")):
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="0.7", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("t0 [M_f after the strain peak]")
    ax.grid(alpha=0.3)
bottom[0].legend(fontsize=8)
fig.suptitle("SXS:BBH:0305 (2,2) news, T = 100 M_f: free-frequency search for the fundamental mode")
fig.savefig("figs/16_freefreq_0305.png", dpi=110)
print("Saved -> figs/16_freefreq_0305.png")
