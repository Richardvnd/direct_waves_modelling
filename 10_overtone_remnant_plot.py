"""Figure for 10_overtone_remnant: remnant error against t0 for N = 0..7, QNMs only (solid) and with the direct-wave
column (dashed), and the recovered (M_f, chi_f) at t0 = 0. Writes figs/10_overtone_remnant.png."""

import matplotlib.pyplot as plt
import numpy as np

import core

NMAX = 7
R = {(m, N): core.read(f"10_overtone_remnant_{m}_N{N}.pkl") for m in ("qnm", "dw") for N in range(NMAX + 1)}
d0 = R[("qnm", 0)]
Mf, chif, t0 = d0["Mf"], d0["chif"], d0["t0"]
colors = plt.colormaps["viridis"](np.linspace(0, 0.95, NMAX + 1))


def errors(d):
    return d["M"] / Mf - 1, d["chi"] - chif


fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]
for N in range(NMAX + 1):
    for m, ls in (("qnm", "-"), ("dw", "--")):
        dM, dchi = errors(R[(m, N)])
        ax.semilogy(t0, np.hypot(dM, dchi), color=colors[N], ls=ls, label=f"N = {N}" if m == "qnm" else None)
ax.plot([], [], "k-", label="QNMs only")
ax.plot([], [], "k--", label="QNMs + direct wave")
ax.axvline(0, color="0.6", lw=0.8, ls=":")
ax.set_xlabel(r"$t_0 - t_{\rm peak}$  [$M_f$]")
ax.set_ylabel(r"$\epsilon = \sqrt{(\delta M_f/M_f)^2 + (\delta\chi_f)^2}$")
ax.set_ylim(1e-4, 1)
ax.grid(alpha=0.3)
ax.legend(ncol=2, fontsize=8)
ax.set_title(f"{d0['sim']} (2,2) strain: nonlinear least squares over $(M_f, \\chi_f)$")

ax = axs[1]
i0 = np.argmin(abs(t0))
for N in range(NMAX + 1):
    for m, mk in (("qnm", "o"), ("dw", "s")):
        dM, dchi = errors(R[(m, N)])
        ax.plot(dM[i0], dchi[i0], mk, color=colors[N], mfc=colors[N] if m == "qnm" else "none", ms=7)
ax.plot([], [], "ko", label="QNMs only")
ax.plot([], [], "ks", mfc="none", label="QNMs + direct wave")
ax.axhline(0, color="0.6", lw=0.8); ax.axvline(0, color="0.6", lw=0.8)
ax.set_xlabel(r"$\delta M_f / M_f$"); ax.set_ylabel(r"$\delta\chi_f$")
ax.set_title(r"recovered remnant at $t_0 = t_{\rm peak}$ (colour = N)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figs/10_overtone_remnant.png", dpi=110)

print("eps at t0 = -10, -5, 0, 5, 10, 20:")
for N in range(NMAX + 1):
    row = []
    for m in ("qnm", "dw"):
        e = np.hypot(*errors(R[(m, N)]))
        row.append(" ".join(f"{e[np.argmin(abs(t0 - x))]:.4f}" for x in (-10, -5, 0, 5, 10, 20)))
    print(f"N={N}: qnm {row[0]} | dw {row[1]}")
