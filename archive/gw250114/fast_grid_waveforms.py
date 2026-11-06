"""Whitened GW250114 data and the 220+221+222 fits with and without the DW term, at each start time.

    fast_grid_waveforms.py [MODEL]    (default 220+221+222)

At each t0 the (M, chi) is the grid MAP of results/grid, and the quadratures are their posterior mean at that point
(averaged over the a_scale nodes with their marginal-likelihood weights). From t0 on, the data and models are those of
that fit's own segment, whitened with the lower Cholesky factor of its ACF (what the likelihood sees). Before t0 the
grey line is the data of an earlier segment (from K_DISPLAY t_M) whitened the same way, for context only: the
whitening filter is long, so the two differ just after t0. Writes figs/waveforms_fast.png.
"""

import os
import sys

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

import fast_grid as fg

KS = range(-20, 11, 5)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "220+221+222"
SUFFIX = "" if MODEL == "220+221+222" else "_" + MODEL
K_DISPLAY = -40
VIEW = (-30, 45)                      # t_M from the peak


def columns(t, f, g, gd):
    """Quadrature columns of each component on t (from the detector's t0), (len(t), 2J), zero before t0."""
    env = np.exp(-g * t[:, None] - 0.5 * gd * t[:, None]**2) * (t[:, None] >= 0)
    ph = 2 * np.pi * f * t[:, None]
    return np.stack([env * np.cos(ph), env * np.sin(ph)], -1).reshape(len(t), -1)


def reconstruct(k, dw, d):
    """MAP (M, chi), the posterior-mean quadratures there, and the components (f, g, gd)."""
    name = MODEL + ("_dw" if dw else "")
    r = np.load(os.path.join(fg.OUT, name, f"t{k}.npz"))
    i, j = np.unravel_index(np.argmax(r["logp"]), r["logp"].shape)
    M, chi = r["M"][i], r["chi"][j]
    modes, a_max = fg.MODELS[MODEL]
    f, g, gd = fg.components(modes, dw, k, Ms=np.array([M]), chis=np.array([chi]))
    G, b = (np.asarray(x[0]) for x in fg.gram(d["t"], d["P"], d["z"], d["fp"], d["fc"], *map(jnp.asarray, (f, g, gd))))
    J = f.shape[1]
    scales, logw = fg.scale_nodes(a_max, J) if J <= fg.MAX_PRODUCT else fg.qmc_nodes(a_max, J)
    s = scales[:, np.tile(np.repeat(np.arange(J), 2), 2)]
    ll, xs = [], []
    for si in s:
        A = np.eye(len(b)) + si[:, None] * G * si[None]
        cho = scipy.linalg.cho_factor(A, lower=True)
        u = scipy.linalg.cho_solve(cho, si * b)
        ll.append(0.5 * (si * b) @ u - np.sum(np.log(np.diag(cho[0]))))
        xs.append(si * u)
    w = np.exp(np.array(ll) + logw - np.max(np.array(ll) + logw))
    return M, chi, (w / w.sum()) @ np.array(xs), (f[0], g[0], gd[0])


def model(t, x, comps, fp, fc, which=None):
    X = columns(t, *comps)
    if which is not None:
        keep = np.zeros(X.shape[1], bool); keep[2 * which:2 * which + 2] = True
        X = X * keep
    n = X.shape[1]
    return fp * X @ x[:n] + fc * X @ x[n:]


def whitened(k):
    """Times (t_M from the peak), whitened strain and a whitening function per detector, for the segment at k."""
    times, strain, acfs, fp, fc = fg.segment(k)
    L = [np.linalg.cholesky(scipy.linalg.toeplitz(a)) for a in acfs]
    white = [lambda y, L=Li: scipy.linalg.solve_triangular(L, y, lower=True) for Li in L]
    return times, times / fg.T_M + k, [w(y) for w, y in zip(white, strain)], white, fp, fc


_, s_ctx, y_ctx, _, _, _ = whitened(K_DISPLAY)
ifos = ["H1", "L1"]

fig, axs = plt.subplots(len(KS), 2, figsize=(12, 1.9 * len(KS)), sharex=True, squeeze=False)
for r, k in enumerate(KS):
    d = fg.data(k)
    fits = {dw: reconstruct(k, dw, d) for dw in (False, True)}
    times, s_own, y_own, white, fp, fc = whitened(k)
    for i in range(2):
        ax = axs[r, i]
        c = (s_ctx[i] > VIEW[0]) & (s_ctx[i] <= k)
        ax.plot(s_ctx[i][c], y_ctx[i][c], color="0.85", lw=1.0)
        v = s_own[i] < VIEW[1]
        sv = s_own[i][v]
        ax.plot(sv, y_own[i][v], color="0.6", lw=1.0, label="whitened data")
        for dw, color in ((False, "C0"), (True, "C3")):
            M, chi, x, comps = fits[dw]
            h = white[i](model(times[i], x, comps, fp[i], fc[i]))
            ax.plot(sv, h[v], color=color, lw=1.2,
                    label=f"{MODEL}{' + DW' if dw else ''}: M = {M:.1f}, χ = {chi:.2f}")
            if dw:
                hdw = white[i](model(times[i], x, comps, fp[i], fc[i], which=len(comps[0]) - 1))
                ax.plot(sv, hdw[v], color="C3", lw=0.9, ls="--", label="its DW part")
                ax.plot(sv, h[v] - hdw[v], color="C3", lw=0.9, ls=":", label="its QNM part")
        ax.axvline(k, color="k", lw=0.8, ls=":")
        ax.axvline(0, color="0.5", lw=0.6)
        ax.legend(fontsize=6, loc="upper right", ncol=1)
        if r == 0:
            ax.set_title(ifos[i])
    axs[r, 0].set_ylabel(f"t0 = {k:+d} t_M")
    print(k, {dw: f"{v[0]:.1f} {v[1]:.2f}" for dw, v in fits.items()}, flush=True)
for ax in axs[-1]:
    ax.set_xlabel("t − t_peak [t_M = 68.4 M_sun]")
    ax.set_xlim(*VIEW)
fig.suptitle("GW250114: whitened data and MAP fits (dotted: t0; IMR M = 68.4, χ = 0.68)")
fig.tight_layout()
fig.savefig(os.path.join(fg.HERE, "figs", f"waveforms_fast{SUFFIX}.png"), dpi=100)
print(f"Saved -> figs/waveforms_fast{SUFFIX}.png")

# the same fits in H1 strain, not whitened: total, DW part and QNM part
fig, axs = plt.subplots(1, len(KS), figsize=(2.6 * len(KS), 3.2), sharey=True)
t = np.linspace(0, 60 * fg.T_M, 600)
for ax, k in zip(axs, KS):
    d = fg.data(k)
    for dw, color in ((False, "C0"), (True, "C3")):
        M, chi, x, comps = reconstruct(k, dw, d)
        h = model(t, x, comps, fp[0], fc[0]) / 1e-21
        ax.plot(t / fg.T_M + k, h, color=color, lw=1.2, label=("QNMs" if not dw else "QNMs + DW") + f" ({M:.0f}, {chi:.2f})")
        if dw:
            hdw = model(t, x, comps, fp[0], fc[0], which=len(comps[0]) - 1) / 1e-21
            ax.plot(t / fg.T_M + k, hdw, "C3--", lw=0.9, label="DW part")
            ax.plot(t / fg.T_M + k, h - hdw, "C3:", lw=0.9, label="QNM part")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_title(f"t0 = {k:+d} t_M", fontsize=9)
    ax.set_xlabel("t − t_peak [t_M]")
    ax.legend(fontsize=6, loc="lower right")
axs[0].set_ylabel("H1 strain of the MAP fit [1e-21]")
fig.tight_layout()
fig.savefig(os.path.join(fg.HERE, "figs", f"waveforms_fast_strain{SUFFIX}.png"), dpi=100)
print(f"Saved -> figs/waveforms_fast_strain{SUFFIX}.png")
