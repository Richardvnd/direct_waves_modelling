"""GW250114 remnant (M_f, chi_f) against start time, with (220 + 221 + GDW) and without (220 + 221 + 222) the direct wave."""

# Setup as archive/gw150914/start_time_scan.py (LVK ringdown settings), except: a 0.2 s window instead of 0.6 s (the
# 220 has long decayed), ACFs from the data, a_scale_max = 1e-18. IMR: GWTC-5 NRSur7dq4. Data: python fetch_data.py GW250114.

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpyro

numpyro.set_host_device_count(4)
numpyro.enable_x64()
import h5py
import matplotlib.pyplot as plt
import numpy as np
import ringdown as rd
import seaborn as sns

sns.set_context("notebook")
sns.set_palette("colorblind")

event = "GW250114"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "gw250114", "data", event)
OUT = os.path.join(HERE, "results", f"{event.lower()}_start_scan")
IMR_FILE = "/data/rvnd2-2/IGWN-GWTC5p0-29ebe06b7_25-GW250114_082203-combined_PEDataRelease.hdf5"
STARTS_M = np.arange(-20, 11, 5)  # start times in remnant masses after the peak
MODELS = {  # (p, s, l, m, n); n = -2 is the GDW in our ringdown fork
    "220 + 221 + 222": [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, 2)],
    "220 + 221 + GDW": [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, -2)],
}
A_SCALE_MAX = 1e-18
M_MIN, M_MAX = 18.4089747, 118.4089747  # LVK mass prior

# IMR remnant posterior (detector-frame final mass)
with h5py.File(IMR_FILE, "r") as f:
    s = f["C00:NRSur7dq4/posterior_samples"]
    imr = {"m": np.array(s["final_mass"]), "chi": np.array(s["final_spin"])}
t_M = rd.qnms.T_MSUN * np.median(imr["m"])  # seconds per remnant mass
t_peak = 1420878141.235932112  # the LVK ringdown t0-ref

def run(name, modes, start_m):
    """Posterior samples of (m, chi) for one model and start time; cached with start_time_scan.py's file names."""
    fname = name.replace(" + ", "_")
    if any(mode[-1] == -2 for mode in modes):  # GDW fits also depend on the constants set in ringdown/qnms.py
        fname += "_gdw" + "_".join(f"{v:g}" for v in rd.qnms.GDW)
    path = os.path.join(OUT, f"{fname}_t{start_m:+.0f}M.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    print(f"{name}: start = peak {start_m:+.0f} M", flush=True)
    t0 = t_peak + start_m * t_M
    fit = rd.Fit(modes=modes)
    fit.set_target(t0, ra=2.3332345218980706, dec=0.1902435607590364, psi=1.3289945095636535, duration=0.2)
    for ifo in ["H1", "L1"]:
        fit.data[ifo] = rd.Data.read(os.path.join(DATA, f"{ifo}_data.h5"), kind="hdf")
    fit.condition_data(ds=4, f_min=10.0)
    fit.compute_acfs(f_min=10.0)
    # t_peak_offset = start - peak [s]; only GDW modes (n = -2) use it
    fit.update_model(a_scale_max=A_SCALE_MAX, m_min=M_MIN, m_max=M_MAX, t_peak_offset=t0 - t_peak)
    fit.run()
    df = fit.result.get_parameter_dataframe()
    samples = {"m": df["m"].to_numpy(), "chi": df["chi"].to_numpy()}
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **samples)
    return samples


if len(sys.argv) > 1:  # fits only, for the given start times
    for t in map(float, sys.argv[1:]):
        for name, modes in MODELS.items():
            run(name, modes, t)
    sys.exit()

results = {name: [run(name, modes, t) for t in STARTS_M] for name, modes in MODELS.items()}
colours = dict(zip(MODELS, ["C0", "C3"]))

ncol = 4
nrow = -(-len(STARTS_M) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.5 * nrow), sharex=True, sharey=True, squeeze=False)
for k, (ax, t) in enumerate(zip(axs.flat, STARTS_M)):
    sns.kdeplot(x=imr["m"], y=imr["chi"], levels=[0.1, 1], fill=True, color="0.5", ax=ax)
    ax.plot(np.median(imr["m"]), np.median(imr["chi"]), "+", c="k", ms=10)
    for name, res in results.items():
        sns.kdeplot(x=res[k]["m"], y=res[k]["chi"], levels=[0.1, 0.5], color=colours[name], linewidths=1.5, ax=ax)
    ax.set_title(rf"$t_0 = t_{{\rm peak}} {t:+.0f}\,M$", fontsize=11)
    ax.set_xlim(M_MIN, M_MAX)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$M_f / M_\odot$")
    ax.set_ylabel(r"$\chi_f$")
for ax in axs.flat[len(STARTS_M):]:  # spare panel holds the legend
    ax.axis("off")
leg_ax = axs.flat[-1] if len(STARTS_M) < axs.size else axs.flat[0]
leg_ax.plot([], [], "+", c="k", ms=10, label="IMR median (90% region\nsmaller than the marker)")
for name, c in colours.items():
    leg_ax.plot([], [], c=c, label=f"{name} (50%, 90%)")
leg_ax.legend(loc="center" if len(STARTS_M) < axs.size else "lower right", fontsize=9)
fig.suptitle(f"{event}: remnant with (GDW) and without (222) the direct wave")
fig.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figs", "5_GW250114_posteriors.png"), dpi=200)

# Median and 90% interval against start time, with the IMR 90% interval shaded
fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
for ax, p, ylabel in zip(axs, ["m", "chi"], [r"$M_f / M_\odot$ (detector frame)", r"$\chi_f$"]):
    lo, med, hi = np.percentile(imr[p], [5, 50, 95])
    ax.axhspan(lo, hi, color="0.85", label="IMR 90%")
    ax.axhline(med, color="0.5", lw=1)
    for k, (name, res) in enumerate(results.items()):
        q = np.array([np.percentile(r[p], [5, 50, 95]) for r in res])
        x = STARTS_M + (k - 0.5) * 0.7  # offset the models slightly
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", capsize=3,
                    color=colours[name], label=name)
    ax.set_ylabel(ylabel)
axs[1].set_ylim(0, 1)
axs[1].set_xlabel(r"Start time $(t_0 - t_{\rm peak}) / M_f$")
axs[0].legend(fontsize=9)
axs[0].set_title(event)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "5_GW250114_start_time.png"), dpi=200)
plt.show()
