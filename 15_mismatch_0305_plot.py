"""Figures for 15_mismatch_0305: mismatch and remnant error against t0 (n <= 3; linestyle = extra term), and the fits."""

import matplotlib.pyplot as plt
import numpy as np

import core
import dw_term

TERMS = {"none": "QNMs only", "LR": "QNMs + LR term (2610.25176)", "DW": "QNMs + tied Gaussian DW (220 anchor)",
         "DW_LR": "QNMs + tied Gaussian DW (light-ring anchor)"}
NS_COMBINED = range(0, 4)
LINESTYLES = ("-", "--", ":", "-.")
COLORS = plt.cm.viridis(np.linspace(0.0, 0.85, len(NS_COMBINED)))


def parts(t, t0, N, term, Mf, chif, C):
    """QNM sum and extra-term part of a fit, evaluated on t (simulation units)."""
    w = [core.kerr((2, 2, n, 1), chif) for n in range(N + 1)]
    qnm = np.exp(-1j * np.outer(t - t0, w) / Mf) @ C[:N + 1]
    if term == "LR":
        return qnm, C[-1] * np.exp(-1j * core.dw_lr(chif) * (t - t0) / Mf)
    if term == "DW":
        return qnm, C[-1] * dw_term.column(t, t0, core.kerr((2, 2, 0, 1), chif), Mf)
    if term == "DW_LR":
        lr = core.light_ring(chif)
        wp = 0.87 * lr.real + 0.55j * lr.imag
        s, s0 = t / Mf, t0 / Mf
        return qnm, C[-1] * np.exp(-1j * wp * (s - s0) - 0.5 * dw_term.GDOT * (s**2 - s0**2))
    return qnm, 0 * qnm


d = core.read("15_mismatch_0305.pkl")
fig, axs = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True)
for term, ls in zip(TERMS, LINESTYLES):
    for N, c in zip(NS_COMBINED, COLORS):
        axs[0].semilogy(d["t0"], d["mm"][(term, N)], color=c, ls=ls, lw=1.4)
        r = d["remnant"][(term, N)]
        axs[1].semilogy(r[:, 0], np.hypot(r[:, 1], r[:, 2]), color=c, ls=ls, lw=1.4)
for ax in axs:
    ax.axvline(0, color="0.7", lw=0.8)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("mismatch at the true remnant")
axs[1].set_ylabel("remnant error ε = |(δM/M, δχ)|")
axs[1].set_xlabel("t0 [M_f after the strain peak]")
axs[0].legend([plt.Line2D([], [], color=c) for c in COLORS], [f"n ≤ {N}" for N in NS_COMBINED],
              fontsize=8, loc="lower left")
axs[1].legend([plt.Line2D([], [], color="0.3", ls=ls) for ls in LINESTYLES], list(TERMS.values()),
              fontsize=8, loc="lower left")
fig.suptitle(f"SXS:BBH:0305 (2,2) news, T = 100 M_f, χ_f = {d['chif']:.3f}")
fig.tight_layout()
fig.savefig("figs/15_mismatch_0305.png", dpi=110)

t, y, Mf, chif = d["t"], d["y"], d["Mf"], d["chif"]
fits = sorted({k[1:] for k in d["fits"]}, key=lambda k: k[1])
fig, axs = plt.subplots(len(fits), len(TERMS), figsize=(4.3 * len(TERMS), 2.6 * len(fits)), sharex=True, squeeze=False)
for i, (N, t0) in enumerate(fits):
    s = t / Mf
    view = (s > -40) & (s < 60)
    for j, term in enumerate(TERMS):
        ax = axs[i, j]
        ax.plot(s[view], np.abs(y[view]), color="0.6", lw=3, label="NR |h|")
        ax.plot(s[view], y[view].real, color="0.75", lw=1, label="NR Re h")
        fit = d["fits"][(term, N, t0)]
        win = view & (s >= t0)
        qnm, extra = parts(t[win], t0 * Mf, N, term, Mf, chif, fit["C"])
        ax.plot(s[win], np.abs(qnm + extra), "k", lw=1.2, label="fit |h|")
        ax.plot(s[win], np.abs(qnm), color="C0", lw=1, label="QNM part")
        if term != "none":
            ax.plot(s[win], np.abs(extra), color="C3", lw=1, label="extra part")
        ax.axvline(t0, color="0.4", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-4 * np.abs(y).max(), 3 * np.abs(y).max())
        ax.text(0.98, 0.92, f"mm = {fit['mm']:.1e}", transform=ax.transAxes, ha="right", fontsize=8)
        if i == 0:
            ax.set_title(f"{TERMS[term]}, n ≤ {N}")
            ax.legend(fontsize=7, loc="lower left")
    axs[i, 0].set_ylabel(f"t0 = {t0:+.0f} M_f")
for ax in axs[-1]:
    ax.set_xlabel("t [M_f after the strain peak]")
fig.tight_layout()
fig.savefig("figs/15_waveforms_0305.png", dpi=100)
print("Saved -> figs/15_mismatch_0305.png, figs/15_waveforms_0305.png")
