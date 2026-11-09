"""Ringdown remnant (M_f, chi_f) against start time for several mode contents, compared with IMR.

GW150914 uses the setup of remnant_vs_imr_GW150914.ipynb. GW250114 uses the LVK ringdown settings
(archive/gw250114/lvk_release/.../gw250114_ringdown_results/results/220+221/.../config.ini: sky position, ds = 4,
f_min = 10 Hz, mass prior, no inclination constraint), with ACFs estimated from the data as for GW150914 rather than
the LVK's PSDs. DEPARTURE FROM LVK: the analysis window is 0.2 s, not the LVK's 0.6 s, for speed (see EVENTS). Start times run from -20 M to +10 M after the peak in steps of 5 M, where M is the
median IMR detector-frame remnant mass. Each fit's samples are cached in results/<event>_start_scan/; delete a file
to rerun that fit.

Usage (from anywhere):  python gw150914/start_time_scan.py [GW150914 | GW250114] [alpha,beta,gamma]

The GDW is the light-ring direct wave with a Gaussian envelope (ringdown/qnms.py). The optional alpha,beta,gamma
overrides its constants for this run (default: those calibrated on the strain by 1_calibration.py); the plots then get
a _gdw<alpha>_<beta>_<gamma> suffix.
"""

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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LVK = os.path.join(ROOT, "archive", "gw250114", "lvk_release", "TGR_companion_S250114ax_results")
EVENTS = {
    "GW150914": dict(
        data=os.path.join(HERE, "data", "GW150914"),
        imr=(os.path.join(HERE, "data", "GW150914", "imr",
                          "IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo.h5"), "C01:Mixed"),
        t_peak=1126259462.4083147,  # geocentre peak time, as in example_GW150914.ipynb
        target=dict(ra=1.95, dec=-1.27, psi=0.82, duration=0.2),
        condition=dict(ds=2, f_min=20.0),
        model=dict(m_min=40.0, m_max=140.0, cosi=-1),
    ),
    "GW250114": dict(
        data=os.path.join(ROOT, "archive", "gw250114", "data", "GW250114"),
        imr=(os.path.join(LVK, "gw250114_bilby", "bilby-NRSur7dq4_prod", "pesummary", "samples",
                          "posterior_samples.h5"), "bilby-NRSur7dq4_prod"),
        t_peak=1420878141.235932112,  # the LVK ringdown t0-ref
        # >>> DEPARTURE FROM LVK: duration = 0.2 s here; the LVK config.ini uses 0.6 s. <<<
        # Each fit's cost grows ~ (samples in the window)^2, and 0.6 s at ds = 4 made a fit take ~13 min (vs ~1-2 min
        # at 0.2 s). The 220 damping time at M_f ~ 68 M_sun is ~1.4 ms, so the signal is gone well within 0.2 s even
        # from t0 = -20 M. The 9 fits completed with 0.6 s are kept in results/gw250114_start_scan/lvk_duration0.6s/.
        # All other GW250114 settings (sky position, psi, ds, f_min, mass prior) are the LVK ones.
        target=dict(ra=2.3332345218980706, dec=0.1902435607590364, psi=1.3289945095636535, duration=0.2),  # LVK: 0.6
        condition=dict(ds=4, f_min=10.0),
        model=dict(m_min=18.4089747, m_max=118.4089747),
    ),
}
EVENT = sys.argv[1] if len(sys.argv) > 1 else "GW150914"
if len(sys.argv) > 2:  # override the GDW constants; read by ringdown when the model is built
    rd.qnms.GDW = tuple(float(v) for v in sys.argv[2].split(","))
PLOT_TAG = "_gdw" + "_".join(f"{v:g}" for v in rd.qnms.GDW) if len(sys.argv) > 2 else ""
CFG = EVENTS[EVENT]
DATA = CFG["data"]
OUT = os.path.join(ROOT, "results", f"{EVENT.lower()}_start_scan")
T_PEAK = CFG["t_peak"]
STARTS_M = np.arange(-20, 11, 5)  # start times in remnant masses after the peak
MODELS = [  # (p, s, l, m, n); n = -2 is the GDW in our ringdown fork. Labels and cache files follow the modes.
    [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1)],
    [(1, -2, 2, 2, 0), (1, -2, 2, 2, -2)],
    [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, 2)],  # one extra mode each
    [(1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, -2)],
]
# The notebook's cap is 5e-20. It is raised here because, starting 20 M before the peak, the 221 needs an
# amplitude ~100 times its peak value, and a cap the posterior presses against would bias M_f and chi_f.
A_SCALE_MAX = 1e-18

# IMR remnant posterior (detector-frame final mass)
with h5py.File(CFG["imr"][0], "r") as f:
    s = f[CFG["imr"][1]]["posterior_samples"]
    imr = {"m": np.array(s["final_mass"]), "chi": np.array(s["final_spin"])}
t_M = rd.qnms.T_MSUN * np.median(imr["m"])  # seconds per remnant mass


def label(modes):
    """'220 + 221 + GDW' etc.; prograde modes only, retrograde (p = -1) ones get an 'r'."""
    return " + ".join(("GDW" if n == -2 else f"{l}{m}{n}") + ("r" if p == -1 else "") for p, _, l, m, n in modes)


def run(modes, start_m):
    """Posterior samples of (m, chi) for one model and start time (cached under a name built from the modes)."""
    name = label(modes).replace(" + ", "_")
    if any(mode[-1] == -2 for mode in modes):  # GDW fits also depend on the constants set in ringdown/qnms.py
        name += "_gdw" + "_".join(f"{v:g}" for v in rd.qnms.GDW)
    path = os.path.join(OUT, f"{name}_t{start_m:+.0f}M.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    t0 = T_PEAK + start_m * t_M
    fit = rd.Fit(modes=modes)
    fit.set_target(t0, **CFG["target"])
    for ifo in ["H1", "L1"]:
        fit.data[ifo] = rd.Data.read(os.path.join(DATA, f"{ifo}_data.h5"), kind="hdf")
    fit.condition_data(**CFG["condition"])
    fit.compute_acfs(f_min=CFG["condition"]["f_min"])
    fit.update_model(a_scale_max=A_SCALE_MAX, t_peak_offset=t0 - T_PEAK, **CFG["model"])
    fit.run()
    df = fit.result.get_parameter_dataframe()
    samples = {"m": df["m"].to_numpy(), "chi": df["chi"].to_numpy()}
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **samples)
    return samples


results = {label(modes): [run(modes, t) for t in STARTS_M] for modes in MODELS}

# Median and 90% interval against start time, with the IMR 90% interval shaded
fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
for ax, p, label in zip(axs, ["m", "chi"], [r"$M_f / M_\odot$ (detector frame)", r"$\chi_f$"]):
    lo, med, hi = np.percentile(imr[p], [5, 50, 95])
    ax.axhspan(lo, hi, color="0.85", label="IMR 90%")
    ax.axhline(med, color="0.5", lw=1)
    for k, (name, res) in enumerate(results.items()):
        q = np.array([np.percentile(r[p], [5, 50, 95]) for r in res])
        x = STARTS_M + (k - (len(results) - 1) / 2) * 0.7  # offset the models slightly
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", capsize=3, label=name)
    ax.set_ylabel(label)
axs[1].set_ylim(0, 1)
axs[1].set_xlabel(r"Start time $(t_0 - t_{\rm peak}) / M_f$")
axs[0].legend(fontsize=9)
axs[0].set_title(EVENT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"start_time_scan{PLOT_TAG}.png"), dpi=200)

# The same posteriors in the (M_f, chi_f) plane: one panel per model, a 90% contour per start time
import seaborn as sns  # noqa: E402

colours = plt.cm.viridis(np.linspace(0, 1, len(STARTS_M)))
ncol = 2 if len(results) % 2 == 0 else len(results)  # QNM and GDW models side by side
nrow = len(results) // ncol
fig, axs = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.5 * nrow), sharex=True, sharey=True, squeeze=False)
for ax, (name, res) in zip(axs.flat, results.items()):
    sns.kdeplot(x=imr["m"], y=imr["chi"], levels=[0.1, 1], fill=True, color="0.6", ax=ax)  # IMR 90%, shaded
    for r, c, t in zip(res, colours, STARTS_M):
        sns.kdeplot(x=r["m"], y=r["chi"], levels=[0.1], color=c, linewidths=1.5, ax=ax)  # 90% contour
        ax.plot([], [], c=c, label=f"{t:+.0f} M")
    ax.set_title(name)
    ax.set_xlim(CFG["model"]["m_min"], CFG["model"]["m_max"])
    ax.set_ylim(0, 1)
for ax in axs[-1]:
    ax.set_xlabel(r"$M_f / M_\odot$ (detector frame)")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\chi_f$")
axs[0, 0].fill_between([], [], color="0.6", label="IMR")
axs[0, 0].legend(title=r"$t_0 - t_{\rm peak}$", fontsize=8, loc="lower right")
fig.suptitle(EVENT + (f"  (GDW constants {rd.qnms.GDW})" if PLOT_TAG else ""))
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"start_time_scan_contours{PLOT_TAG}.png"), dpi=200)
plt.show()
