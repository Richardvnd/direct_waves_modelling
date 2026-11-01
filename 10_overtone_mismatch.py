"""Giesler et al. (2019) Fig. 1-style mismatch against start time for (2,2,n<=N), N = 0..7, on the SXS:BBH:0305 (2,2)
strain at the true remnant, by least squares; then again with the tied Gaussian direct-wave column (dw_term) added.
Writes figs/10_overtone_mismatch.png."""

import matplotlib.pyplot as plt
import numpy as np

import core
import dw_term

SIM = "SXS:BBH:0305"
T0S = np.arange(-20.0, 40.01, 0.5)
T = 100.0
NMAX = 7

wf = core.load(SIM, kind="strain")
Mf, chif = wf.Mf, wf.chif
t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])
w = np.array([core.kerr((2, 2, n, 1), chif) for n in range(NMAX + 1)])
print(SIM, f"Mf={Mf:.4f} chif={chif:.4f}")


def mismatch(B, yw):
    model = B @ np.linalg.lstsq(B, yw, rcond=1e-14)[0]
    return 1 - abs(np.vdot(model, yw)) / np.sqrt(np.vdot(model, model).real * np.vdot(yw, yw).real)


mm = np.zeros((2, NMAX + 1, len(T0S)))
for k, t0 in enumerate(T0S):
    tw, yw = core.window(t, y, t0 * Mf, T * Mf)
    dw = dw_term.column(tw, t0 * Mf, w[0], Mf)[:, None]
    for N in range(NMAX + 1):
        B = np.exp(-1j * np.outer(tw - t0 * Mf, w[:N + 1]) / Mf)
        mm[0, N, k] = mismatch(B, yw)
        mm[1, N, k] = mismatch(np.hstack([B, dw]), yw)
core.save(dict(sim=SIM, t0=T0S, T=T, mm=mm), "10_overtone_mismatch.pkl")

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = plt.colormaps["viridis"](np.linspace(0, 0.95, NMAX + 1))
for N in range(NMAX + 1):
    ax.semilogy(T0S, mm[0, N], color=colors[N], ls="-", label=f"N = {N}")
    ax.semilogy(T0S, mm[1, N], color=colors[N], ls="--")
ax.plot([], [], "k-", label="QNMs only")
ax.plot([], [], "k--", label="QNMs + direct wave")
ax.axvline(0, color="0.6", lw=0.8, ls=":")
ax.set_title(f"{SIM} (2,2) strain")
ax.set_xlabel(r"$t_0 - t_{\rm peak}$  [$M_f$]")
ax.set_ylabel(r"mismatch $\mathcal{M}$")
ax.set_ylim(3e-7, 1)
ax.grid(alpha=0.3)
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig("figs/10_overtone_mismatch.png", dpi=110)
for N in range(NMAX + 1):
    i0 = np.argmin(abs(T0S))
    print(f"N={N}: mm(t0=0) {mm[0, N, i0]:.2e} -> {mm[1, N, i0]:.2e} | min over t0 {mm[0, N].min():.2e} -> {mm[1, N].min():.2e}")
