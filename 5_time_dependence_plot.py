"""Figures and table for 5_time_dependence: drift of the damped term against t0, the chirped term's peak frequency and
slope, and the extra term's amplitude referred to the strain peak."""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import core

files = sorted(f for f in glob.glob(os.path.join(core.RESULTS, "5_time_dependence_*.pkl")) if "summary" not in f)
runs = [core.read(os.path.basename(f)) for f in files]
CASES = [("S1", 15.0), ("n2", 15.0), ("S1", 30.0)]

fig, axs = plt.subplots(len(CASES), 4, figsize=(18, 3.6 * len(CASES)), squeeze=False)
summary = {}
for row, (content, T) in zip(axs, CASES):
    for k, d in enumerate(runs):
        lr = core.light_ring(d["chif"])
        rows = [d["rows"][(content, T, t0)] for t0 in d["t0"]]
        t0 = d["t0"]
        wd = np.array([r["damped"] for r in rows])
        wc = np.array([r["chirped"] for r in rows])
        color = plt.cm.viridis(d["chif"])
        row[0].plot(t0, wd[:, 0] / lr.real, "-", color=color)
        row[0].plot(t0, wc[:, 0] / lr.real, ":", color=color)
        row[1].plot(t0, wd[:, 1] / -lr.imag, "-", color=color)
        row[1].plot(t0, wc[:, 1] / -lr.imag, ":", color=color)
        ad = np.abs([r["damped_amp0"] for r in rows])
        al = np.abs([r["lr_amp0"] for r in rows])
        ac = np.abs([r["chirped_amp0"] for r in rows])
        norm = ad[np.argmin(np.abs(t0))]
        row[2].semilogy(t0, ad / norm, "-", color=color)
        row[2].semilogy(t0, al / norm, "--", color=color)
        row[2].semilogy(t0, ac / norm, ":", color=color)
        fd = np.array([r["damped_frac"] for r in rows])
        fc = np.array([r["chirped_frac"] for r in rows])
        fl = np.array([r["lr_frac"] for r in rows])
        row[3].plot(t0, 1 - fd, "-", color=color)
        row[3].plot(t0, 1 - fc, ":", color=color)
        row[3].plot(t0, 1 - fl, "--", color=color)
        sel = (t0 >= -5) & (t0 <= 10)
        summary.setdefault((content, T), []).append(dict(
            sim=d["sim"], chif=d["chif"],
            damped_re_slope=np.polyfit(t0[sel], wd[sel, 0], 1)[0], damped_im_slope=np.polyfit(t0[sel], wd[sel, 1], 1)[0],
            chirp_wp_sd=np.std(wc[sel, :2], axis=0), chirp_wp_mean=np.mean(wc[sel, :2], axis=0),
            chirp_wdot_mean=np.mean(wc[sel, 2:], axis=0), chirp_wdot_sd=np.std(wc[sel, 2:], axis=0),
            amp_spread_damped=np.std(np.log(ad[sel])), amp_spread_lr=np.std(np.log(al[sel])),
            amp_spread_chirp=np.std(np.log(ac[sel])),
            resid_damped=np.median(1 - fd[sel]), resid_chirp=np.median(1 - fc[sel]), resid_lr=np.median(1 - fl[sel])))
    row[0].set_ylabel(f"{content}, T={T:g}\nRe w / (m Omega_LR)")
    row[1].set_ylabel("-Im w / lambda")
    row[2].set_ylabel("|A| at peak (rel. t0=0)")
    row[3].set_ylabel("residual fraction left")
    row[3].set_yscale("log")
    row[0].set_ylim(0.4, 1.3); row[1].set_ylim(0, 3); row[2].set_ylim(1e-2, 1e2)
for ax in axs[-1]:
    ax.set_xlabel("t0 [M_f]")
axs[0, 0].set_title("solid: damped; dotted: chirped w_p")
axs[0, 2].set_title("solid: damped; dashed: LR fixed; dotted: chirped")
fig.tight_layout()
fig.savefig("figs/5_time_dependence.png", dpi=80)
core.save(summary, "5_time_dependence_summary.pkl")
for key, rs in summary.items():
    print(key)
    for r in rs:
        print(f"  {r['sim']:<22} chi={r['chif']:.2f} damped slope Re {r['damped_re_slope']:+.4f} Im {r['damped_im_slope']:+.4f} | "
              f"chirp w_p {r['chirp_wp_mean'][0]:.3f}-{r['chirp_wp_mean'][1]:.3f}i (sd {r['chirp_wp_sd'][0]:.3f},{r['chirp_wp_sd'][1]:.3f}) "
              f"wdot {r['chirp_wdot_mean'][0]:+.4f},{r['chirp_wdot_mean'][1]:+.4f} (sd {r['chirp_wdot_sd'][0]:.4f},{r['chirp_wdot_sd'][1]:.4f}) | "
              f"ln|A| sd: damped {r['amp_spread_damped']:.2f} LR {r['amp_spread_lr']:.2f} chirp {r['amp_spread_chirp']:.2f} | "
              f"resid: damped {r['resid_damped']:.1e} chirp {r['resid_chirp']:.1e} LR {r['resid_lr']:.1e}")
