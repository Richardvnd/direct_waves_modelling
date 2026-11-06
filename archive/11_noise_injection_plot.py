"""Figure for 11_noise_injection: per SNR, against t0: 90% coverage of the true remnant, the posterior width of chi_f
and the Bayes factor for adding the direct-wave term. Writes figs/11_noise_injection.png."""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import core

runs = sorted((core.read(os.path.basename(f)) for f in glob.glob(os.path.join(core.RESULTS, "11_noise_injection_snr*.pkl"))),
              key=lambda d: d["snr"])
STYLE = {"N0": ("C0", "-"), "N1": ("C1", "-"), "N0+DW": ("C0", "--"), "N1+DW": ("C1", "--")}
fig, axs = plt.subplots(3, len(runs), figsize=(4.2 * len(runs), 10), sharex=True, sharey="row")
for col, d in enumerate(runs):
    t0, chif = np.array(d["t0"]), d["chif"]
    for name, (c, ls) in STYLE.items():
        rows = [d["rows"][(x, name)] for x in t0]
        cov = [r["covered"][1:].mean() for r in rows]
        width = [np.median(r["sd_chi"][1:]) for r in rows]
        axs[0, col].plot(t0, cov, color=c, ls=ls, marker="o", ms=3, label=name)
        axs[1, col].plot(t0, width, color=c, ls=ls, marker="o", ms=3)
    for base, c in (("N0", "C0"), ("N1", "C1")):
        lnb = np.array([d["rows"][(x, base + "+DW")]["logZ"][1:] - d["rows"][(x, base)]["logZ"][1:] for x in t0])
        q = np.percentile(lnb, [16, 50, 84], axis=1)
        axs[2, col].plot(t0, q[1], color=c, marker="o", ms=3, label=f"{base}+DW vs {base}")
        axs[2, col].fill_between(t0, q[0], q[2], color=c, alpha=0.2)
    axs[0, col].axhline(0.9, color="0.5", lw=0.8, ls=":")
    axs[2, col].axhline(0, color="0.5", lw=0.8)
    axs[0, col].set_title(f"post-peak SNR {d['snr']:g}")
    axs[2, col].set_xlabel(r"$t_0 - t_{\rm peak}$  [$M_f$]")
axs[0, 0].set_ylabel("fraction of 200 noise draws with\ntruth inside the 90% region")
axs[1, 0].set_ylabel("posterior sd of $\\chi_f$\n(median over noise draws)")
axs[2, 0].set_ylabel(r"$\ln$ Bayes factor for adding the term" + "\n(median, 16-84%)")
axs[2, 0].set_yscale("symlog", linthresh=1)
axs[0, 0].legend(fontsize=8); axs[2, 0].legend(fontsize=8)
for ax in axs.flat:
    ax.grid(alpha=0.3)
fig.suptitle("SXS:BBH:0305 in aLIGO design noise ($M_f$ = 68 $M_\\odot$, face-on, one detector)")
fig.tight_layout()
fig.savefig("figs/11_noise_injection.png", dpi=90)

for d in runs:
    print(f"SNR {d['snr']:g}")
    for x in d["t0"]:
        line = []
        for base in ("N0", "N1"):
            lnb = d["rows"][(x, base + "+DW")]["logZ"][1:] - d["rows"][(x, base)]["logZ"][1:]
            line.append(f"{base}: lnB med {np.median(lnb):+6.1f} P(>0) {np.mean(lnb > 0):.2f}")
        print(f"  t0 {x:+g}: " + " | ".join(line))
