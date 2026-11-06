"""Figures for 6_population: model adequacy and evidence across the catalogue, the extra frequency's drift with t0 and
its dependence on content, the light-ring ratios against spin (with the rational filter), and how special the
light-ring frequency is on the likelihood surface."""

import matplotlib.pyplot as plt
import numpy as np

import core

d = core.read("6_population.pkl")
rows = d["rows"]
CONTENTS = ["S1", "n2", "n3", "n4", "n6"]
T0S = sorted({r["t0"] for r in rows})
LABEL = {"S1": "n<=1 (S1)", "n2": "n<=2", "n3": "n<=3", "n4": "n<=4", "n6": "n<=6"}


def pick(content, T, t0, key):
    return np.array([r[key] for r in rows if r["content"] == content and r["T"] == T and r["t0"] == t0])


def band(ax, x, values, color, label, ls="-"):
    q = np.array([np.nanpercentile(v, [16, 50, 84]) if len(v) else [np.nan] * 3 for v in values])
    ax.plot(x, q[:, 1], ls, color=color, label=label)
    ax.fill_between(x, q[:, 0], q[:, 2], color=color, alpha=0.15)


# 1. Adequacy and evidence.
fig, axs = plt.subplots(1, 4, figsize=(22, 4.5))
for k, c in enumerate(CONTENTS):
    axs[3].plot(T0S, [np.mean(pick(c, 40.0, t0, "chi2dof_qnm") > 1) for t0 in T0S], color=f"C{k}", label=LABEL[c])
    band(axs[0], T0S, [pick(c, 15.0, t0, "chi2dof_qnm") for t0 in T0S], f"C{k}", LABEL[c])
    band(axs[0], T0S, [pick(c, 15.0, t0, "chi2dof_free") for t0 in T0S], f"C{k}", None, ls=":")
    band(axs[1], T0S, [pick(c, 15.0, t0, "logZ_free") - pick(c, 15.0, t0, "logZ_next") for t0 in T0S], f"C{k}", LABEL[c])
    axs[2].plot(T0S, [np.mean(pick(c, 15.0, t0, "chi2dof_qnm") > 1) for t0 in T0S], color=f"C{k}", label=LABEL[c])
axs[0].set_yscale("log"); axs[0].axhline(1, color="k", lw=0.8)
axs[0].set_ylabel("chi^2/dof (solid: QNMs only; dotted: + free extra term)")
axs[1].set_yscale("symlog", linthresh=10); axs[1].axhline(0, color="k", lw=0.8)
axs[1].set_ylabel("ln Z(free extra term) - ln Z(next overtone)")
axs[2].set_ylabel("fraction of runs with chi^2/dof > 1 (QNMs only), T = 15")
axs[3].set_ylabel("same, T = 40")
for ax in axs:
    ax.set_xlabel("t0 [M_f]"); ax.legend(fontsize=7)
fig.suptitle(f"{len({r['sim'] for r in rows})} aligned runs, (2,2) news, T = 15 M_f unless stated, GP noise from the two highest resolutions (16-84% bands)")
fig.tight_layout(); fig.savefig("figs/6_adequacy.png", dpi=80); plt.close(fig)

# 2. Drift of the extra frequency with t0 (only where the QNM-only fit is inadequate).
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
for k, c in enumerate(CONTENTS):
    for T, ls in ((15.0, "-"), (40.0, "--")):
        Xs, Ys = [], []
        for t0 in T0S:
            ok = pick(c, T, t0, "chi2dof_qnm") > 1
            Xs.append(pick(c, T, t0, "X")[ok]); Ys.append(pick(c, T, t0, "Y")[ok])
        band(axs[0], T0S, Xs, f"C{k}", f"{LABEL[c]}, T={T:g}", ls)
        band(axs[1], T0S, Ys, f"C{k}", None, ls)
filt = [np.array([(r["filter_now"].real / core.light_ring(r["chif"]).real,
                   r["filter_now"].imag / core.light_ring(r["chif"]).imag) for r in rows
                  if r["content"] == "S1" and r["T"] == 15.0 and r["t0"] == t0 and "filter_now" in r]) for t0 in T0S]
band(axs[0], T0S, [f[:, 0] for f in filt], "k", "rational filter at t = t0 (direct_waves_LR)", ":")
band(axs[1], T0S, [f[:, 1] for f in filt], "k", None, ":")
axs[0].axhline(core.DW_A, color="r", lw=0.8); axs[1].axhline(core.DW_B, color="r", lw=0.8)
axs[0].set_ylabel("Re w / (m Omega_LR)"); axs[1].set_ylabel("-Im w / lambda")
axs[0].set_ylim(0.5, 1.4); axs[1].set_ylim(0, 3.5)
for ax in axs:
    ax.set_xlabel("t0 [M_f]")
axs[0].legend(fontsize=7, ncol=2)
fig.suptitle("Best extra frequency in light-ring units (runs where the QNM-only fit has chi^2/dof > 1); red: 0.73, 0.68")
fig.tight_layout(); fig.savefig("figs/6_drift.png", dpi=80); plt.close(fig)

# 3. Against spin at t0 = 0, S1, T = 15, with the filter.
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
rs = [r for r in rows if r["content"] == "S1" and r["T"] == 15.0 and r["t0"] == 0.0]
chif = np.array([r["chif"] for r in rs]); q = np.array([r["q"] for r in rs])
filt = np.array([(r["chif"], r["filter_now"].real / core.light_ring(r["chif"]).real,
                  r["filter_now"].imag / core.light_ring(r["chif"]).imag) for r in rs if "filter_now" in r])
for ax, key, col, ref in ((axs[0], "X", 1, core.DW_A), (axs[1], "Y", 2, core.DW_B)):
    sc = ax.scatter(chif, [r[key] for r in rs], c=np.log(q), s=14, cmap="viridis", label="Bayesian fit (S1, t0=0, T=15)")
    ax.scatter(filt[:, 0], filt[:, col], marker="x", color="r", s=14, label="rational filter at t=0")
    ax.axhline(ref, color="r", lw=0.8)
    ax.set_xlabel("chi_f")
axs[0].set_ylabel("Re w / (m Omega_LR)"); axs[1].set_ylabel("-Im w / lambda")
axs[0].legend(fontsize=7); fig.colorbar(sc, ax=axs, label="ln q")
fig.savefig("figs/6_vs_spin.png", dpi=80); plt.close(fig)

# 4. How special is the light ring?
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
for k, c in enumerate(["S1", "n2", "n4"]):
    band(axs[0], T0S, [pick(c, 15.0, t0, "lr_share") for t0 in T0S], f"C{k}", f"{LABEL[c]}: light ring")
    band(axs[0], T0S, [pick(c, 15.0, t0, "horizon_share") for t0 in T0S], f"C{k}", f"{LABEL[c]}: horizon", ":")
    band(axs[1], T0S, [pick(c, 15.0, t0, "area90") for t0 in T0S], f"C{k}", LABEL[c])
axs[0].set_ylabel("Delta chi^2(reference) / Delta chi^2(best)")
axs[1].set_ylabel("area of the w-plane within 90% of the best Delta chi^2")
for ax in axs:
    ax.set_xlabel("t0 [M_f]"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/6_sensitivity.png", dpi=80); plt.close(fig)
