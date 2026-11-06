"""Amplitude stability: least-squares fits at the true remnant of (2,2,n<=N), N = 0..3, without and with the tied
Gaussian direct-wave column, against t0. Every amplitude is referred to the strain peak (QNMs: C e^{i w t0 / M_f};
direct wave: A0 e^{i w_p s0 + GDOT s0^2 / 2}), so a stable term gives a flat line.
Usage: 12_amplitude_stability.py SIM [kind]. Writes figs/12_amplitude_stability_<sim>_<kind>.png."""

import sys

import matplotlib.pyplot as plt
import numpy as np

import core
import dw_term

SIM = sys.argv[1]
KIND = sys.argv[2] if len(sys.argv) > 2 else "strain"
T0S = np.arange(-15.0, 30.01, 0.5)
T = 100.0
NMAX = 3
PLATEAU = (-5.0, 10.0)

wf = core.load(SIM, kind=KIND)
Mf, chif = wf.Mf, wf.chif
t, y = np.asarray(wf.times), np.asarray(wf[(2, 2)])
w = np.array([core.kerr((2, 2, n, 1), chif) for n in range(NMAX + 1)])
wp = dw_term.omega_p(w[0])
print(SIM, KIND, f"Mf={Mf:.4f} chif={chif:.4f}")

amps = {}                       # (N, dw) -> (len(T0S), N+1 [+1]) complex, referred to the peak
for N in range(NMAX + 1):
    for dw in (False, True):
        rows = []
        for t0 in T0S:
            tw, yw = core.window(t, y, t0 * Mf, T * Mf)
            B = np.exp(-1j * np.outer(tw - t0 * Mf, w[:N + 1]) / Mf)
            if dw:
                B = np.hstack([B, dw_term.column(tw, t0 * Mf, w[0], Mf)[:, None]])
            C = np.linalg.lstsq(B, yw, rcond=1e-14)[0]
            ref = np.exp(1j * w[:N + 1] * t0)
            if dw:
                ref = np.r_[ref, np.exp(1j * wp * t0 + 0.5 * dw_term.GDOT * t0**2)]
            rows.append(C * ref)
        amps[(N, dw)] = np.array(rows)

fig, axs = plt.subplots(2, NMAX + 1, figsize=(4.4 * (NMAX + 1), 7.5), sharex=True, sharey="row")
colors = plt.colormaps["viridis"](np.linspace(0, 0.85, NMAX + 1))
plateau = (T0S >= PLATEAU[0]) & (T0S <= PLATEAU[1])
print(f"fractional spread of |A| (sd/mean) and phase sd (rad) over t0 in {PLATEAU}:")
for N in range(NMAX + 1):
    for dw, ls in ((False, "-"), (True, "--")):
        A = amps[(N, dw)]
        line = []
        for k in range(A.shape[1]):
            is_dw = dw and k == N + 1
            c = "k" if is_dw else colors[k]
            axs[0, N].semilogy(T0S, abs(A[:, k]), color=c, ls=ls,
                               label=("direct wave" if is_dw else f"n = {k}") if dw else None)
            ph = np.unwrap(np.angle(A[:, k]))
            axs[1, N].plot(T0S, ph - 2 * np.pi * np.round(ph[plateau].mean() / (2 * np.pi)), color=c, ls=ls)
            a = A[plateau, k]
            line.append(f"{'DW' if is_dw else 'n' + str(k)}: {np.std(abs(a)) / np.mean(abs(a)):.3f}/"
                        f"{np.std(np.unwrap(np.angle(a))):.2f}")
        print(f"  N={N} {'+DW' if dw else '   '}: " + "  ".join(line))
    axs[0, N].set_title(f"N = {N}  (solid: QNMs only, dashed: + direct wave)", fontsize=9)
    axs[1, N].set_xlabel(r"$t_0 - t_{\rm peak}$  [$M_f$]")
    for ax in axs[:, N]:
        ax.axvspan(*PLATEAU, color="0.9", zorder=0)
        ax.grid(alpha=0.3)
axs[0, 0].set_ylabel("|amplitude| at the strain peak")
axs[1, 0].set_ylabel("phase at the strain peak [rad]")
axs[0, NMAX].legend(fontsize=8)
axs[0, 0].set_ylim(1e-3, 1e3)
fig.suptitle(f"{SIM} (2,2) {KIND}: amplitudes against start time, true remnant")
fig.tight_layout()
name = f"figs/12_amplitude_stability_{SIM.split(':')[-1]}_{KIND}.png"
fig.savefig(name, dpi=90)
print("Saved ->", name)
