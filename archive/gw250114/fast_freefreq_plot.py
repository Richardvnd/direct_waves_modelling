"""Figure for fast_freefreq.py: the free second component of GW250114 against start time, with the 220 fixed at IMR.

    fast_freefreq_plot.py [RUN]      (a directory of results/freefreq: a1e-19 (default), a5e-19, a1e-18_wide,
                                      a1e-19_fixdw, ...)

The (f, tau) posterior at t0 = 0..8 t_M (filled: data, 50% and 90%), with the same search on noise-free injections
of the best-fit 220 + 221 (blue) and 220 + DW (orange) at that t0. Markers: the IMR 220, 221 and 222; the DW's line
runs from its damping at t0 to that 5 t_M later (its damping grows in time). For a wide run the log axes span the whole prior.
For a fixdw run (220 and DW both fixed) the injections are 220 + DW + 221 (blue) and 220 + DW alone (green, the null),
the panels are t0 = -10..10, and the titles give ln B of adding the 221 and the free mode to 220 + DW.
Writes figs/freefreq_fast[_RUN].png.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fast_freefreq as ff
import fast_grid as fg

RUN = sys.argv[1] if len(sys.argv) > 1 else "a1e-19"
# the DW variant of the run: a<A>[_wide]_<V> or a<A>_fix<V>
VARIANT = next((v for v in sorted(fg.DW_VARIANTS, key=len, reverse=True)
                if RUN.endswith("_" + v) or RUN.endswith("_fix" + v)), "dw")
FIXDW = "_fix" in RUN
KS_PANELS = (-10, -6, -3, 0, 2, 4, 6, 8, 10) if FIXDW else range(0, 9)
C_221, C_DW, C_NULL = "#1f77b4", "#d35400", "#2ca02c"
INJ = ((("logp_inj221", C_221, "injected 220 + DW + 221"), ("logp_injnull", C_NULL, "injected 220 + DW (null)"))
       if FIXDW else (("logp_inj221", C_221, "injected 220 + 221"), ("logp_injDW", C_DW, "injected 220 + DW")))

res = {k: np.load(os.path.join(ff.OUT, RUN, f"t{k}.npz")) for k in KS_PANELS}
fq, gq = ff.kerr_hz([(2, 2, 0), (2, 2, 1), (2, 2, 2)])


def density(lp):
    p = np.exp(lp - lp.max())
    return p / p.sum()


def levels(p, masses=(0.9, 0.5)):
    s = np.sort(p.ravel())[::-1]
    c = np.cumsum(s)
    return [s[np.searchsorted(c, m)] for m in masses]


fig, axs = plt.subplots(3, 3, figsize=(13, 12), sharex=True, sharey=True, layout="constrained")
for ax, k in zip(axs.ravel(), KS_PANELS):
    r = res[k]
    f, tau = r["f"], 1e3 / r["g"]
    p = density(r["logp"])
    ax.contourf(f, tau, p.T, levels=levels(p) + [p.max() * 1.01], colors=["0.75", "0.5"])
    for key, color, _ in INJ:
        q = density(r[key])
        ax.contour(f, tau, q.T, levels=levels(q), colors=color, linestyles=["-", "--"][::-1], linewidths=1.3)
    for n, m in enumerate(("o", "s", "^")):
        ax.plot(fq[n], 1e3 / gq[n], m, color="k", mfc="w" if n else "k", ms=7, label=f"IMR 22{n}")
    fdw, gdw, gdot = ff.dw_hz(k, VARIANT)
    g_end = gdw + gdot * 5 * fg.T_M
    ax.plot([fdw, fdw], [1e3 / gdw, 1e3 / g_end], color=C_DW, lw=2.5, solid_capstyle="round")
    ax.plot(fdw, 1e3 / gdw, "D", color=C_DW, ms=7, label="DW at t0 (line: to t0 + 5)")
    z = dict(zip(r["lnz_models"], r["lnz"]))
    if FIXDW:
        ax.set_title(f"t0 = {k} t_M:  ln B vs 220+DW: +221 {z['220+DW+221'] - z['220+DW']:+.1f}, "
                     f"+free {z['220+DW+free'] - z['220+DW']:+.1f}", fontsize=9)
    else:
        ax.set_title(f"t0 = {k} t_M:  ln B(DW / 221) = {z['220+DW'] - z['220+221']:+.1f}", fontsize=10)
    if "wide" in RUN or FIXDW:                      # the whole prior, on log axes
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(f.min(), f.max())
        ax.set_ylim(tau.min(), tau.max())
        ax.set_xticks([x for x in (20, 50, 100, 200, 500, 1000, 2000) if f.min() <= x <= f.max()])
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    else:
        ax.set_xlim(100, 500)
        ax.set_ylim(0.5, 5)
    ax.grid(alpha=0.3)
for ax in axs[-1]:
    ax.set_xlabel("f [Hz]")
for ax in axs[:, 0]:
    ax.set_ylabel("τ [ms]")
h = [plt.Rectangle((0, 0), 1, 1, color="0.5")] + [plt.Line2D([], [], color=c) for _, c, _ in INJ]
handles, labels = axs[0, 0].get_legend_handles_labels()
axs[0, 0].legend(h + handles, ["data (50%, 90%)"] + [lab for *_, lab in INJ] + labels, fontsize=7,
                 loc="upper right")
r = res[0]
fixed = ("220 and DW fixed" if FIXDW else "220 fixed") + ("" if VARIANT == "dw" else f" (DW: {VARIANT})")
fig.suptitle(f"GW250114: {fixed} at IMR (68.4 Msun, 0.68) + one free damped sinusoid; a_scale_max = {float(r['a_max']):g}, "
             f"flat prior f = {r['f'].min():.0f}–{r['f'].max():.0f} Hz, 1/τ = {r['g'].min():.0f}–{r['g'].max():.0f} /s")

path = os.path.join(fg.HERE, "figs", "freefreq_fast.png" if RUN == "a1e-19" else f"freefreq_fast_{RUN}.png")
fig.savefig(path, dpi=100)
print("Saved ->", path)
