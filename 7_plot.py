"""Tables and figure for 7_term_models and 7_nuisance_remnant."""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import core

MODELS = ("D", "G1", "G2", "C")
runs = [core.read(os.path.basename(f)) for f in sorted(glob.glob(os.path.join(core.RESULTS, "7_term_models_*.pkl")))]
print(len(runs), "runs (term models)")
keys = sorted(runs[0]["rows"], key=lambda k: (k[0], k[1], k[2]))
print(f"{'content':>7} {'T':>4} {'t0':>5} | median fraction left: " + " ".join(f"{m:>8}" for m in MODELS)
      + " | median lnZ - lnZ_D: " + " ".join(f"{m:>6}" for m in MODELS[1:]) + " | P(lnZ_G1 > lnZ_D) | G2 gdot")
for k in keys:
    rows = [d["rows"][k] for d in runs]
    frac = [np.median([r[m]["frac_left"] for r in rows]) for m in MODELS]
    dz = [np.nanmedian([r[m]["logZ"] - r["D"]["logZ"] for r in rows]) for m in MODELS[1:]]
    p = np.mean([r["G1"]["logZ"] > r["D"]["logZ"] for r in rows])
    gd = np.array([r["G2"]["p"][2] for r in rows])
    print(f"{k[0]:>7} {k[1]:>4g} {k[2]:>5g} | " + " ".join(f"{x:8.1e}" for x in frac) + "    | "
          + " ".join(f"{x:6.1f}" for x in dz) + f" | {p:.2f} | {gd.mean():.4f} +- {gd.std():.4f}")

# Does w_p stay put as t0 changes (a single component should give the same w_p and amplitude at every t0)?
print("\nspread over t0 = -5..10 (median over runs): sd of Re w_p / (m Omega_LR), sd of -Im w_p / lambda, sd ln|A_peak|")
for content in ("S1", "n2"):
    for T in (15.0, 30.0):
        line = f"{content} T={T:g}: "
        for m in MODELS:
            sr, si, sa = [], [], []
            for d in runs:
                lr = d["lr"]
                rows = [d["rows"][(content, T, t0)] for t0 in (-5.0, 0.0, 5.0, 10.0)]
                sr.append(np.std([r[m]["p"][0] / lr.real for r in rows]))
                si.append(np.std([r[m]["p"][1] / -lr.imag for r in rows]))
                sa.append(np.std([np.log(abs(r[m]["amp0"])) for r in rows]))
            line += f"{m}: {np.median(sr):.3f} {np.median(si):.3f} {np.median(sa):.2f} | "
        print(line)

print("\nG1 peak frequency, S1 T=15 (mean, sd over runs) by t0:")
for t0 in (-5.0, 0.0, 5.0, 10.0):
    X = [d["rows"][("S1", 15.0, t0)]["G1"]["p"][0] / d["lr"].real for d in runs]
    Y = [d["rows"][("S1", 15.0, t0)]["G1"]["p"][1] / -d["lr"].imag for d in runs]
    W = [d["rows"][("S1", 15.0, t0)]["G1"]["p"][0] / core.kerr((2, 2, 0, 1), d["chif"]).real for d in runs]
    print(f"  t0={t0:+g}: X {np.mean(X):.3f} ({np.std(X):.3f})  Y {np.mean(Y):.3f} ({np.std(Y):.3f})  "
          f"Re/Re w220 {np.mean(W):.3f} ({np.std(W):.3f})")

# Remnant with the term as a nuisance
rem = [core.read(os.path.basename(f)) for f in sorted(glob.glob(os.path.join(core.RESULTS, "7_nuisance_remnant_*.pkl")))]
print(f"\n{len(rem)} runs (nuisance remnant): median eps [range]")
NAMES = ("none", "D-LR", "D-free", "G1-free")
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, N in zip(axs, (1, 2, 3)):
    print(f"n<={N}")
    for name in NAMES:
        e = np.array([[d["remnant"][(name, N, t0)]["eps"] for t0 in d["t0"]] for d in rem])
        t0 = rem[0]["t0"]
        ax.semilogy(t0, np.median(e, axis=0), "o-", label=name)
        ax.fill_between(t0, e.min(axis=0), e.max(axis=0), alpha=0.15)
        print(f"  {name:>8}: " + " ".join(f"{a:+g}:{np.median(c):.3f}" for a, c in zip(t0, e.T)))
    ax.set_title(f"prograde (2,2,n<={N}), T = 100"); ax.set_xlabel("t0 [M_f]")
axs[0].set_ylabel("eps = |(dM/M, dchi)|  (median, range over runs)"); axs[0].legend()
fig.tight_layout()
fig.savefig("figs/7_nuisance_remnant.png", dpi=80)

# Linear (no free nonlinear parameter) nuisance terms, next to the earlier models
lin = {d["sim"]: d for d in (core.read(os.path.basename(f))
                             for f in sorted(glob.glob(os.path.join(core.RESULTS, "7_linear_nuisance_*.pkl"))))}
if lin:
    print(f"\n{len(lin)} runs (linear nuisance): median eps")
    for N in (1, 2, 3):
        print(f"n<={N}")
        for name in ("none", "D-LR", "G1-free", "G1-tied", "SVD-1", "SVD-2", "SVD-3"):
            src = [lin[d["sim"]] if name in ("G1-tied", "SVD-1", "SVD-2", "SVD-3") else d for d in rem if d["sim"] in lin]
            e = np.array([[s["remnant"][(name, N, t0)]["eps"] for t0 in s["t0"]] for s in src])
            print(f"  {name:>8}: " + " ".join(f"{a:+g}:{np.median(c):.3f}" for a, c in zip(src[0]["t0"], e.T)))
