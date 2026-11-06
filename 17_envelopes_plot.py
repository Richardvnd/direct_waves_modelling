"""Figures for 17_envelopes: the calibrated envelopes, and the median over the held-out runs of the mismatch and the
remnant error against t0, one line per envelope."""

import importlib

import matplotlib.pyplot as plt
import numpy as np

import core

env = importlib.import_module("17_envelopes")
LABELS = {"none": "QNMs only", "gauss_current": "Gaussian (current)", "gauss": "Gaussian (recalibrated)",
          "sech": "sech", "sech_kappa": "sech, decay at κ", "lorentz": "Lorentzian", "damped": "damped sinusoid"}
COLORS = {"none": "0.6", "gauss_current": "k", "gauss": "C0", "sech": "C3", "sech_kappa": "C1", "lorentz": "C2",
          "damped": "C4"}

d = core.read("17_envelopes.pkl")
fig, axs = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")

ax = axs[0, 0]
s = np.linspace(-40, 30, 701)
chif = 0.692
for m in env.MODELS[1:]:
    if m == "gauss_current":
        w = core.kerr((2, 2, 0, 1), chif)
        E = 1.19 * w.imag * s - 0.004 * s**2
    else:
        E = env.log_env(m, d["params"][m], s, chif)
    ax.plot(s, E - E.max(), color=COLORS[m], label=LABELS[m])
ax.set_ylim(-6, 0.5)
ax.set_xlabel("s [M_f after the strain peak]")
ax.set_ylabel("log envelope (peak = 0), χ_f = 0.69")
ax.set_title("calibrated envelopes")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

for ax, N in zip(axs[0, 1:], (1, 2)):
    for m in env.MODELS:
        med = np.median([d["mm"][(m, sim, N)] for sim in d["test"]], axis=0)
        ax.semilogy(d["t0"], med, color=COLORS[m], label=LABELS[m])
    ax.set_title(f"mismatch at true remnant, n ≤ {N} (held-out median)")
for ax, N in zip(axs[1, 1:], (1, 2)):
    for m in env.MODELS:
        eps = [np.hypot(*d["remnant"][(m, sim, N)][:, 1:3].T) for sim in d["test"]]
        ax.semilogy(d["t0_remnant"], np.median(eps, axis=0), "o-", ms=3, color=COLORS[m], label=LABELS[m])
    ax.set_title(f"remnant error ε, n ≤ {N} (held-out median)")
for ax in axs[:, 1:].ravel():
    ax.axvline(0, color="0.7", lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("t0 [M_f after the strain peak]")
    ax.set_xlim(-30, 30)

ax = axs[1, 0]
names = env.MODELS
x = np.arange(len(names))
for k, (part, marker) in enumerate((("train", "o"), ("test", "s"))):
    ax.plot(x + 0.1 * (2 * k - 1), [d["objective"][m][part] for m in names], marker, color="0.3" if k else "0.6",
            label=f"{part} runs")
ax.set_xticks(x, [LABELS[m] for m in names], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("mean log10 mismatch, n ≤ 2, t0 = −20..0")
ax.set_title("calibration objective")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.savefig("figs/17_envelopes.png", dpi=100)
print("Saved -> figs/17_envelopes.png")
