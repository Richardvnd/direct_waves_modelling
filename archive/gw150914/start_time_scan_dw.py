"""GW150914 remnant (M_f, chi_f) posterior against start time, with and without the direct wave.

Compares 220 + 221 + GDW (with the DW) against 220 + 221 + 222 (without: the same number of modes, with a third
QNM in place of the GDW) at start times from -20 M to +10 M after the peak in steps of 5 M, where M is the
median IMR detector-frame remnant mass. The fit setup is that of remnant_vs_imr_GW150914.ipynb and
start_time_scan.py (data, conditioning, ACFs, sky position, priors, t_peak_offset), with the amplitude cap
raised as in start_time_scan.py. Fits are cached in results/gw150914_start_scan/ under the same names as
start_time_scan.py, so the two scripts share them; delete a file to rerun that fit.

Usage (from anywhere):  python gw150914/start_time_scan_dw.py
"""

import os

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

event = "GW150914"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data", event)
OUT = os.path.join(ROOT, "results", f"{event.lower()}_start_scan")
STARTS_M = np.arange(-20, 11, 5)  # start times in remnant masses after the peak
MODELS = {  # (p, s, l, m, n); n = -2 is the GDW in our ringdown fork
    "220 + 221 + 222": [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, 2)],
    "220 + 221 + GDW": [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, -2)],
}
# The notebook's cap is 5e-20. As in start_time_scan.py it is raised because, starting 20 M before the peak, the
# 221 needs an amplitude ~100 times its peak value, and a cap the posterior presses against would bias M_f and chi_f.
A_SCALE_MAX = 1e-18

# IMR remnant posterior: GWTC-2.1 PE release (zenodo.org/records/6513631), detector-frame final mass
imr_file = os.path.join(DATA, "imr", "IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo.h5")
with h5py.File(imr_file, "r") as f:
    s = f["C01:Mixed/posterior_samples"]
    imr = {"m": np.array(s["final_mass"]), "chi": np.array(s["final_spin"])}
t_M = rd.qnms.T_MSUN * np.median(imr["m"])  # seconds per remnant mass
t_peak = 1126259462.4083147  # geocentre peak time (the start time of example_GW150914)


def run(name, modes, start_m):
    """Posterior samples of (m, chi) for one model and start time; cached with start_time_scan.py's file names."""
    fname = name.replace(" + ", "_")
    if any(mode[-1] == -2 for mode in modes):  # GDW fits also depend on the constants set in ringdown/qnms.py
        fname += "_gdw" + "_".join(f"{v:g}" for v in rd.qnms.GDW)
    path = os.path.join(OUT, f"{fname}_t{start_m:+.0f}M.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    print(f"{name}: start = peak {start_m:+.0f} M")
    t0 = t_peak + start_m * t_M
    fit = rd.Fit(modes=modes)
    fit.set_target(t0, ra=1.95, dec=-1.27, psi=0.82, duration=0.2)
    for ifo in ["H1", "L1"]:
        fit.data[ifo] = rd.Data.read(os.path.join(DATA, f"{ifo}_data.h5"), kind="hdf")
    fit.condition_data(ds=2, f_min=20.0)
    fit.compute_acfs(f_min=20.0)
    # t_peak_offset = start - peak [s]; only GDW modes (n = -2) use it
    fit.update_model(a_scale_max=A_SCALE_MAX, m_min=40.0, m_max=140.0, cosi=-1, t_peak_offset=t0 - t_peak)
    fit.run()
    df = fit.result.get_parameter_dataframe()
    samples = {"m": df["m"].to_numpy(), "chi": df["chi"].to_numpy()}
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **samples)
    return samples


results = {name: [run(name, modes, t) for t in STARTS_M] for name, modes in MODELS.items()}
colours = dict(zip(MODELS, ["C0", "C3"]))

# Mass-spin posteriors: one panel per start time, both models' 50% and 90% contours over the IMR 90% region
ncol = 4
nrow = -(-len(STARTS_M) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.5 * nrow), sharex=True, sharey=True, squeeze=False)
for k, (ax, t) in enumerate(zip(axs.flat, STARTS_M)):
    sns.kdeplot(x=imr["m"], y=imr["chi"], levels=[0.1, 1], fill=True, color="0.75", ax=ax)
    for name, res in results.items():
        sns.kdeplot(x=res[k]["m"], y=res[k]["chi"], levels=[0.1, 0.5], color=colours[name], linewidths=1.5, ax=ax)
    ax.set_title(rf"$t_0 = t_{{\rm peak}} {t:+.0f}\,M$", fontsize=11)
    ax.set_xlim(40, 140)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$M_f / M_\odot$")
    ax.set_ylabel(r"$\chi_f$")
for ax in axs.flat[len(STARTS_M):]:  # spare panel holds the legend
    ax.axis("off")
leg_ax = axs.flat[-1] if len(STARTS_M) < axs.size else axs.flat[0]
leg_ax.fill_between([], [], color="0.75", label="IMR 90%")
for name, c in colours.items():
    leg_ax.plot([], [], c=c, label=f"{name} (50%, 90%)")
leg_ax.legend(loc="center" if len(STARTS_M) < axs.size else "lower right", fontsize=9)
fig.suptitle(f"{event}: remnant with (GDW) and without (222) the direct wave")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "start_time_scan_dw_posteriors.png"), dpi=200)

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
fig.savefig(os.path.join(OUT, "start_time_scan_dw.png"), dpi=200)
plt.show()
