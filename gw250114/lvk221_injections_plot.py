"""Would the LVK 221 be seen on top of the DW? lvk221_injections.py against the data.

    lvk221_injections_plot.py          (needs lvk221_injections.py and injections.py --signals data)

Panels: ln B(220+DW+221 vs 220+DW) and ln B(220+DW vs 220+221) against t0: median and 5-95% over the off-source
noise injections for each signal, zero-noise injections (thin), and GW250114 (black). Prints, per t0, the fraction of
injections at least as 221-free as the data (the p-value of the data under each signal). Writes
figs/lvk221_injections.png.
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import fast_grid as fg
import injections as inj
import lvk221_injections as L

SIGNALS = {"a": ("LVK 220+221 (their model)", "#1f77b4"), "b": ("DW + LVK 221", "#7b3294"),
           "b_lo": ("DW + LVK 221 (5th-percentile amplitude)", "#d35400")}
STATS = {"add221": ("ln B(220+DW+221 vs 220+DW)", lambda z: z[:, 3] - z[:, 2]),
         "dw_221": ("ln B(220+DW vs 220+221)", lambda z: z[:, 2] - z[:, 1])}


def load(signal, zero):
    out = []
    for path in sorted(glob.glob(os.path.join(L.OUT, f"{signal}_*.npz"))):
        tag = os.path.basename(path)[len(signal) + 1:-4]
        if (tag.startswith("zero") if zero else tag[0] in "+-"):
            r = np.load(path)
            out.append((r["k"], r["lnz"]))
    return out


def main():
    r = np.load(os.path.join(inj.OUT, "data.npz"))
    data_k, data_z = list(r["k"]), r["lnz"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    table = {}
    for ax, (key, (label, stat)) in zip(axs, STATS.items()):
        for sig, (slabel, color) in SIGNALS.items():
            runs = load(sig, False)
            if not runs:
                continue
            ks = runs[0][0]
            v = np.array([stat(z) for _, z in runs])
            lo, med, hi = np.percentile(v, [5, 50, 95], axis=0)
            ax.fill_between(ks, lo, hi, color=color, alpha=0.2)
            ax.plot(ks, med, "-", color=color, lw=2, label=f"{slabel}: median, 5-95% ({len(runs)} noise segments)")
            for kz, z in load(sig, True):
                ax.plot(kz, stat(z), "-", color=color, lw=0.5, alpha=0.6)
            d = np.array([stat(data_z)[data_k.index(k)] for k in ks])
            if key == "add221":
                table[sig] = (ks, np.mean(v <= d[None, :], axis=0), med, d)
            else:
                table[sig + "_dw"] = (ks, np.mean(v >= d[None, :], axis=0), med, d)
        ks = sorted(set(data_k) & set(L.KS))
        ax.plot(ks, [stat(data_z)[data_k.index(k)] for k in ks], "k-o", ms=4, lw=2, label="GW250114")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_yscale("symlog", linthresh=5)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("t0 − t_peak [t_M]")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"GW250114 against injections of the LVK 220+221 fit at t0 = {L.T_LVK} t_M (continued as pure QNMs) "
                 "in off-source noise; thin: zero noise")
    path = os.path.join(fg.HERE, "figs", "lvk221_injections.png")
    fig.savefig(path, dpi=100)
    print("Saved ->", path)
    for sig, (ks, p, med, d) in table.items():
        what = "P(inj ln B(+221|DW) <= data)" if not sig.endswith("_dw") else "P(inj ln B(DW vs 221) >= data)"
        print(f"\n{sig}: {what}")
        for k, pk, m, dk in zip(ks, p, med, d):
            print(f"  t0 = {k:+4g}: data {dk:+7.1f}, injections median {m:+8.1f}, p = {pk:.3f}")


if __name__ == "__main__":
    main()
