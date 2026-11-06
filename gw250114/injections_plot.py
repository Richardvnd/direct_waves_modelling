"""Is GW250114 what NR with a 221 looks like at this SNR? The injections of injections.py against the data.

    injections_plot.py          (needs injections.py --signals NR null data)

Columns: ln B(220 + DW vs 220 + 221), ln B(220 + DW + 221 vs 220 + DW), and the damping time and frequency of the free
second mode with the 220 fixed (posterior median), against t0. NR (SXS:BBH:0305 fitted to the event) and null (best-fit
220 + DW) injections: zero noise (thick) and each off-source noise segment (thin); the data in black. Prints the
fraction of noisy NR injections at least as DW-like as the data. Writes figs/injections.png.
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import fast_freefreq as ff
import fast_grid as fg
import injections as inj

COLORS = {"NR": "#1f77b4", "null": "#d35400"}


def summary(path):
    r = np.load(path)
    z = r["lnz"]
    p = np.exp(r["logp"] - r["logp"].max(axis=(1, 2), keepdims=True))
    med = lambda x, w: x[np.searchsorted(np.cumsum(w) / w.sum(), 0.5)]
    tau = np.array([1e3 / med(r["g"], q.sum(0)) for q in p])
    f = np.array([med(r["f"], q.sum(1)) for q in p])
    return dict(k=r["k"], dw_221=z[:, 2] - z[:, 1], add221=z[:, 3] - z[:, 2], tau=tau, f=f)


def main():
    data = summary(os.path.join(inj.OUT, "data.npz"))
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.5), layout="constrained")
    keys = [("dw_221", "ln B(220+DW vs 220+221)"), ("add221", "ln B(220+DW+221 vs 220+DW)"),
            ("tau", "free mode τ [ms] (median)"), ("f", "free mode f [Hz] (median)")]
    sims = {}
    for signal, color in COLORS.items():
        for path in sorted(glob.glob(os.path.join(inj.OUT, f"{signal}_*.npz"))):
            s = summary(path)
            zero = path.endswith("_zero.npz")
            sims.setdefault(signal, []).append(s) if not zero else None
            for ax, (key, _) in zip(axs, keys):
                ax.plot(s["k"], s[key], color=color, lw=2.5 if zero else 0.6, alpha=1 if zero else 0.5,
                        label=f"{signal} injection, zero noise" if zero else None)
    for ax, (key, lab) in zip(axs, keys):
        ax.plot(data["k"], data[key], "k-o", ms=3, lw=1.8, label="GW250114")
        ax.set_title(lab, fontsize=11)
        ax.set_xlabel("t0 − t_peak [t_M]")
        ax.grid(alpha=0.3)
    for ax in axs[:2]:
        ax.axhline(0, color="k", lw=0.8)
    ff.CHI_IMR = 0.68
    _, g = ff.kerr_hz([(2, 2, 0), (2, 2, 1)])
    f, _ = ff.kerr_hz([(2, 2, 0), (2, 2, 1)])
    ks = data["k"]
    dws = np.array([ff.dw_hz(k) for k in ks])
    axs[2].axhline(1e3 / g[1], color="g", ls="--", lw=1, label="Kerr 221")
    axs[2].plot(ks, 1e3 / dws[:, 1], "m--", lw=1, label="tied DW")
    axs[3].axhline(f[1], color="g", ls="--", lw=1)
    axs[3].plot(ks, dws[:, 0], "m--", lw=1)
    axs[2].legend(fontsize=8)
    axs[0].legend(fontsize=8)
    fig.suptitle("GW250114 against SXS:BBH:0305 (fitted to the event) and 220+DW injections in off-source noise")
    path = os.path.join(fg.HERE, "figs", "injections.png")
    fig.savefig(path, dpi=100)
    print("Saved ->", path)

    print(f"{'t0':>4s} {'data':>7s} {'NR zero':>8s} {'NR noisy: median [range]':>28s} {'P(NR >= data)':>14s}"
          f" {'null noisy median':>18s}   (ln B DW vs 221)")
    zero = summary(os.path.join(inj.OUT, "NR_zero.npz"))
    for i, k in enumerate(ks):
        nr = np.array([s["dw_221"][i] for s in sims["NR"]])
        nu = np.array([s["dw_221"][i] for s in sims["null"]])
        print(f"{k:+4g} {data['dw_221'][i]:+7.1f} {zero['dw_221'][i]:+8.1f} {np.median(nr):+10.1f} "
              f"[{nr.min():+.1f}, {nr.max():+.1f}]      {np.mean(nr >= data['dw_221'][i]):10.1f}   {np.median(nu):+10.1f}")
    print("ln B(+221 | DW):")
    for i, k in enumerate(ks):
        nr = np.array([s["add221"][i] for s in sims["NR"]])
        print(f"{k:+4g} data {data['add221'][i]:+6.1f}  NR zero {zero['add221'][i]:+6.1f}  NR noisy median "
              f"{np.median(nr):+6.1f} [{nr.min():+.1f}, {nr.max():+.1f}]")


if __name__ == "__main__":
    main()
