"""Our free second mode (220 fixed at IMR, fast_freefreq.py) against the LVK posteriors of Fig. 2 of arXiv:2509.08099:
220+d221 (M, chi free) and 2DS, 90%, at t0 = 0, 3, 6, 9 t_M. Writes figs/fig2_comparison.png."""
import glob
import os
import h5py, numpy as np, matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import fast_grid as fg, fast_freefreq as ff
R = "lvk_release/TGR_companion_S250114ax_results/gw250114_ringdown_results/results/"
DIRS = {"d221": R + "220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_df221_dg221_broad_40Ksamps/engine",
        "2DS": R + "agnostic/DS2/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_ell2n2_gorder/engine"}
def lvk(name, k):
    for p in glob.glob(DIRS[name] + "/*/result.nc"):
        if abs((float(os.path.basename(os.path.dirname(p))) - fg.T0_REF) / fg.T_M - k) < .05:
            with h5py.File(p) as h:
                return h["posterior"]["f"][:].reshape(-1, 2), 1e3 / h["posterior"]["g"][:].reshape(-1, 2)
def hpd(p, q=.9):
    s = np.sort(p.ravel())[::-1]; return s[np.searchsorted(np.cumsum(s), q)]
F, T = np.meshgrid(np.linspace(100, 600, 200), np.linspace(0.3, 10, 200), indexing="ij")
def kde(f, t):
    p = gaussian_kde(np.vstack([f[::5], t[::5]]))(np.vstack([F.ravel(), T.ravel()])).reshape(F.shape); return p / p.sum()
fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True, layout="constrained")
for ax, k in zip(axs, (0, 3, 6, 9)):
    r = np.load(f"results/freefreq/a1e-19/t{k}.npz")
    p = np.exp(r["logp"] - r["logp"].max()); fgrid, tg = np.meshgrid(r["f"], 1e3 / r["g"], indexing="ij")
    # HPD in (f, g), flat prior there, as fast_freefreq_plot
    p /= p.sum()
    ax.contourf(fgrid, tg, p, [hpd(p), p.max() + 1], colors=["0.6"], alpha=.6)
    s = lvk("d221", k)
    if s is not None:
        for j, ls in ((0, "-"), (1, "--")):
            q = kde(s[0][:, j], s[1][:, j]); ax.contour(F, T, q, [hpd(q)], colors=["#1f77b4"], linestyles=ls)
    s = lvk("2DS", k)
    if s is not None:
        for j, ls in ((0, "-"), (1, "--")):
            q = kde(s[0][:, j], s[1][:, j]); ax.contour(F, T, q, [hpd(q)], colors=["#d62728"], linestyles=ls)
    ff.CHI_IMR = 0.68
    fq, gq = ff.kerr_hz([(2, 2, 0), (2, 2, 1)])
    ax.plot(fq, 1e3 / gq, "ks"); ax.set_title(f"t0 = {k} t_M"); ax.set_xlabel("f [Hz]"); ax.set_xlim(100, 600); ax.grid(alpha=.3)
axs[0].set_ylabel("τ [ms]")
axs[0].plot([], [], color="0.6", lw=6, label="ours: free mode, 220 fixed at IMR")
axs[0].plot([], [], color="#1f77b4", label="LVK 220+δ221 (220 solid, 221 dashed)")
axs[0].plot([], [], color="#d62728", label="LVK 2DS (slow solid, fast dashed)")
axs[0].plot([], [], "ks", label="IMR 220, 221"); axs[0].legend(fontsize=7)
fig.savefig("figs/fig2_comparison.png", dpi=100); print("saved")
