"""Figures 1, 2 and 4 of the GW250114 spectroscopy paper (arXiv:2509.08099): LVK's released results against the reruns
(rerun.py), and the reruns without and with the tied Gaussian direct-wave term.

    plots.py

Writes figs/fig1_reproduction.png, figs/fig1_dw.png, figs/fig2_reproduction.png, figs/fig2_dw.png, figs/fig4.png.
"""

import glob
import os

import arviz as az
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qnm
import scipy.stats
import seaborn as sns
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, "lvk_release", "TGR_companion_S250114ax_results")
LVK = os.path.join(REL, "gw250114_ringdown_results", "results")
OURS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
T_MSUN = 4.925490947641267e-06
T0_REF, M_REF = 1420878141.235932112, 68.4089747
T_M = M_REF * T_MSUN
A_SCALE = 1e-20
LVK_DIRS = {
    "220+221": "220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz",
    "220+221+222": "220+221+222/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_high_a_scale_max",
    "2DS": "agnostic/DS2/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_ell2n2_gorder",
    "220+d221": "220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_df221_dg221_broad_40Ksamps",
}
# index of the plotted component (the 221, or the more damped of the two sinusoids); the DW term is the last component
COMPONENT = {"220+221": 1, "220+221+222": 1, "2DS": 1}
C_LVK, C_OURS, C_PYRING = "0.35", "#c0392b", "#2471a3"
C_QNM, C_DW = "#1f4e79", "#d35400"
os.makedirs(FIGS, exist_ok=True)


def load_lvk(model, keys=("a", "f", "g")):
    """{t0 in t_M: {key: (n_samples, n_modes)}} from the LVK result files."""
    out = {}
    for path in glob.glob(os.path.join(LVK, LVK_DIRS[model], "engine", "*", "result.nc")):
        k = round((float(os.path.basename(os.path.dirname(path))) - T0_REF) / T_M, 1)
        post = az.from_netcdf(path).posterior
        out[k] = {x: post[x].stack(s=("chain", "draw")).transpose("s", ...).values for x in keys if x in post}
    return out


def load_ours(model):
    out = {}
    for path in glob.glob(os.path.join(OURS, model, "t*.npz")):
        k = float(os.path.basename(path)[1:-4])
        d = np.load(path)
        out[k] = {x: d[x] for x in d.files}
    return out


def load_pyring(model):
    """LVK pyRing 221 amplitudes (the paper's Fig. 1 bottom panel), as in their 221_over_time notebook."""
    tag = {"220+221": "221", "220+221+222": "222"}[model]
    out = {}
    for k in range(16):
        f = os.path.join(REL, "gw250114_pyring_results", "GW250114",
                         f"GW250114A_NRSur7dq4HighFCalDownloadedDataExternalCustomPSDs_Kerr_{tag}_{k:d}M_weighted_posterior",
                         "Nested_sampler", "posterior.dat")
        if not os.path.exists(f):
            continue
        df = pd.DataFrame(np.genfromtxt(f, names=True))
        x = df["cosiota"]
        a = (df["A2221_1"] * (1 + x)**2 + df["A2221_2"] * (1 - x)**2) * np.sqrt(5 / (64 * np.pi))
        # pyRing amplitudes are in units of 1e-21; column 1 so that the 221 index matches the ringdown results
        out[float(k)] = {"a": np.c_[np.zeros(len(a)), np.asarray(a) * 1e-21]}
    return out


def amplitude_series(res, comp, tmax=15):
    ts = sorted(t for t in res if t <= tmax)
    med = np.array([np.median(res[t]["a"][:, comp]) for t in ts]) / A_SCALE
    h50 = np.array([az.hdi(res[t]["a"][:, comp], hdi_prob=0.5) for t in ts]) / A_SCALE
    h90 = np.array([az.hdi(res[t]["a"][:, comp], hdi_prob=0.9) for t in ts]) / A_SCALE
    return np.array(ts), med, h50, h90


def plot_amplitudes(ax, res, comp, color, label, shift=0.0, sigma=None, marker="o", mfc=None):
    if not res:
        return
    ts, med, h50, h90 = amplitude_series(res, comp)
    ax.errorbar(ts + shift, med, [med - h90[:, 0], h90[:, 1] - med], fmt="none", ecolor=color, lw=1)
    ax.errorbar(ts + shift, med, [med - h50[:, 0], h50[:, 1] - med], fmt="none", ecolor=color, lw=2.5)
    ax.plot(ts + shift, med, marker, ms=4, color=color, mfc=mfc or color, ls="", label=label)
    if sigma:
        p = scipy.stats.norm.cdf(sigma) - scipy.stats.norm.cdf(-sigma)
        lo = np.array([az.hdi(res[t]["a"][:, comp], hdi_prob=p)[0] for t in ts]) / A_SCALE
        ax.fill_between(ts, 0, lo, hatch="//", facecolor="none", edgecolor=color, lw=0, alpha=0.5)


def decay_band(ax, res, comp, t_ref=6.0, color="grey"):
    """Amplitude expected from exponential decay of the component measured at t_ref (grey bands of the paper)."""
    if t_ref not in res or "g" not in res[t_ref]:
        return
    a, g = res[t_ref]["a"][:, comp], res[t_ref]["g"][:, comp]
    t = np.arange(3, 16.0, 0.5)
    amps = a[:, None] * np.exp(-g[:, None] * T_M * (t - t_ref)) / A_SCALE
    for q in (0.5, 0.9):
        h = np.array([az.hdi(amps[:, j], hdi_prob=q) for j in range(len(t))])
        ax.fill_between(t, h[:, 0], h[:, 1], color=color, alpha=0.12, lw=0, zorder=-10)
    ax.plot(t, np.median(amps, axis=0), color=color, alpha=0.4, zorder=-10)


def finish_amp_axis(ax, ylab, ymax):
    ax.set_xlim(-0.4, 15.4)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylab)
    ax.set_xticks(range(0, 16, 2))
    ax.set_xticks(range(0, 16), minor=True)
    ax.tick_params(which="both", top=True, right=True)
    ax.legend(fontsize=8, loc="upper right")


AMP_LABELS = {"2DS": (r"$A_{\rm most\,damped}\ [10^{-20}]$", 1.0), "220+221": (r"$A_{221}\ [10^{-20}]$", 1.5),
              "220+221+222": (r"$A_{221}\ [10^{-20}]$", 1.5)}
TITLES = {"2DS": "Agnostic 2DS (ringdown)", "220+221": "220+221", "220+221+222": "220+221+222"}


def fig1_reproduction():
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True)
    for ax, model in zip(axs, ("2DS", "220+221", "220+221+222")):
        lvk, ours = load_lvk(model), load_ours(model)
        c = COMPONENT[model]
        decay_band(ax, lvk, c)
        plot_amplitudes(ax, lvk, c, C_LVK, "LVK ringdown (data release)", shift=-0.15,
                        sigma=3.0 if model == "2DS" else None)
        plot_amplitudes(ax, ours, c, C_OURS, "rerun (this work)", shift=0.15)
        if model != "2DS":
            plot_amplitudes(ax, load_pyring(model), 1, C_PYRING, "LVK pyRing (paper's Fig. 1)", shift=0.0, marker="s",
                            mfc="w")
        ax.set_title(TITLES[model], fontsize=10)
        finish_amp_axis(ax, *AMP_LABELS[model])
    axs[-1].set_xlabel(r"$t_> = t - t_{\rm peak}\ [t_{M_f}]$")
    fig.suptitle("GW250114, Fig. 1: LVK results vs rerun (grey: decay predicted from the LVK $t_>=6\\,t_{M_f}$ fit)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig1_reproduction.png"), dpi=150)


def fig1_dw():
    fig, axs = plt.subplots(4, 1, figsize=(7.5, 12.5), sharex=True)
    for i, model in enumerate(("2DS", "220+221", "220+221+222")):
        ax = axs[i]
        ours, dw = load_ours(model), load_ours(model + "_dw")
        c = COMPONENT[model]
        decay_band(ax, ours, c, color=C_QNM)
        decay_band(ax, dw, c, color=C_DW)
        plot_amplitudes(ax, ours, c, C_QNM, f"{model}", shift=-0.15, sigma=3.0 if model == "2DS" else None)
        plot_amplitudes(ax, dw, c, C_DW, f"{model} + DW", shift=0.15, sigma=3.0 if model == "2DS" else None)
        ax.set_title(TITLES[model] + ": without and with the direct-wave term", fontsize=10)
        finish_amp_axis(ax, *AMP_LABELS[model])
        # direct-wave amplitude at the start time
        n = len(next(iter(dw.values()))["a"][0]) if dw else 0
        plot_amplitudes(axs[3], dw, n - 1, f"C{i}", f"{model} + DW", shift=0.15 * (i - 1), marker="D")
    axs[3].set_title("Direct-wave amplitude at the start time", fontsize=10)
    finish_amp_axis(axs[3], r"$A_{\rm DW}\ [10^{-20}]$", None)
    axs[3].set_ylim(0)
    axs[-1].set_xlabel(r"$t_> = t - t_{\rm peak}\ [t_{M_f}]$")
    fig.suptitle("GW250114, Fig. 1 with the tied Gaussian direct-wave term (bands: decay predicted from $t_>=6\\,t_{M_f}$)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig1_dw.png"), dpi=150)


def imr_qnms():
    path = os.path.join(REL, "gw250114_bilby", "bilby-NRSur7dq4_prod", "pesummary", "samples", "posterior_samples.h5")
    with h5py.File(path, "r") as f:
        pe = f["bilby-NRSur7dq4_prod/posterior_samples"][:]
    m, chi = pe["final_mass"], pe["final_spin"]
    out = {}
    for name, (ell, n) in {"220": (2, 0), "221": (2, 1), "440": (4, 0)}.items():
        mode = qnm.modes_cache(s=-2, l=ell, m=ell, n=n)
        w = np.array([mode(c)[0] for c in chi])
        out[name] = (w.real / (2 * np.pi * T_MSUN * m), -1e3 * T_MSUN * m / w.imag)
    return out


def kde_contour(ax, f, tau, color, ls="-", lw=1.3, nmax=5000):
    if len(f) > nmax:  # thin for speed; the 90% contour is unchanged at this sample size
        idx = np.random.default_rng(0).choice(len(f), nmax, replace=False)
        f, tau = np.asarray(f)[idx], np.asarray(tau)[idx]
    sns.kdeplot(x=f, y=tau, levels=[0.1], color=color, linestyles=ls, linewidths=lw, ax=ax)


FT_COLORS = {9: "#1f77b4", 6: "#e377c2", 3: "#2ca02c"}


def ft_panel(ax, d221, ds2, imr, pseob, title, dw_label=""):
    for name, (f, tau) in imr.items():
        kde_contour(ax, f, tau, "k", lw=1)
    for k in (3.0, 6.0, 9.0):
        if k in d221:
            f, g = d221[k]["f"], d221[k]["g"]
            kde_contour(ax, f[:, 0], 1e3 / g[:, 0], FT_COLORS[int(k)])
            kde_contour(ax, f[:, 1], 1e3 / g[:, 1], FT_COLORS[int(k)], ls="--")
        ax.plot([], [], color=FT_COLORS[int(k)], label=rf"220+$\delta$221{dw_label}, $t_>={k:.0f}\,t_{{M_f}}$")
    if 9.0 in ds2:
        f, g = ds2[9.0]["f"], ds2[9.0]["g"]
        kde_contour(ax, f[:, 0], 1e3 / g[:, 0], "#d62728")
        kde_contour(ax, f[:, 1], 1e3 / g[:, 1], "#d62728", ls="--")
        ax.plot([], [], color="#d62728", label=rf"2DS{dw_label}, $t_>=9\,t_{{M_f}}$")
    kde_contour(ax, pseob["f_pSEOB_220"], 1e3 * pseob["tau_pSEOB_220"], "#ff7f0e")
    kde_contour(ax, pseob["f_pSEOB_440"], 1e3 * pseob["tau_pSEOB_440"], "#ff7f0e", ls="-.")
    ax.plot([], [], color="#ff7f0e", label="pSEOBNR (LVK samples)")
    ax.plot([], [], color="k", label="IMR (LVK samples)")
    ax.set_xlim(80, 690)
    ax.set_ylim(0.1, 10.4)
    ax.set_xlabel(r"$f$ [Hz]")
    ax.set_ylabel(r"$\tau$ [ms]")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(top=True, right=True)


def fig2(kind):
    imr = imr_qnms()
    pseob = np.load(os.path.join(REL, "gw250114_pseobnr", "pseob_remnant_samples.npz"))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    if kind == "reproduction":
        ft_panel(axs[0], load_lvk("220+d221"), load_lvk("2DS"), imr, pseob, "LVK ringdown (data release)")
        ft_panel(axs[1], load_ours("220+d221"), load_ours("2DS"), imr, pseob, "rerun (this work)")
        name = "fig2_reproduction.png"
    else:
        ft_panel(axs[0], load_ours("220+d221"), load_ours("2DS"), imr, pseob, "rerun, QNMs only")
        ft_panel(axs[1], load_ours("220+d221_dw"), load_ours("2DS_dw"), imr, pseob, "rerun, with the direct-wave term",
                 dw_label="+DW")
        name = "fig2_dw.png"
    fig.suptitle("GW250114, Fig. 2: 90% regions (solid: 220 or longer-lived sinusoid; dashed: 221 or shorter-lived)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, name), dpi=150)


def fig4():
    """Left: the paper's Fig. 4 from LVK's pSEOBNR samples (full signal; not rerun). Right: post-peak ringdown analogue,
    220+221+440 with deviations in the 220 and 440 modes, without and with the direct-wave term."""
    res = pd.read_csv(os.path.join(REL, "gw250114_pseobnr", "pSEOBNRv5PHM_pesummary.dat"), sep=r"\s+")
    res = res[(res["dtau440"] < 0.8) & (res["domega440"] < 0.8)]
    hier = np.load(os.path.join(REL, "gw250114_pseobnr", "hierarchical", "pSEOB", "pseob_hier_pop.npz"))
    pse = {"df220": res["domega220"].values, "dtau220": res["dtau220"].values, "df440": res["domega440"].values}
    hie = {"df220": hier["pop_domega_220"], "dtau220": hier["pop_dtau_220"]}
    labels = {"df220": r"$\delta\hat f_{220}$", "dtau220": r"$\delta\hat\tau_{220}$", "df440": r"$\delta\hat f_{440}$"}
    x = np.linspace(-0.8, 0.8, 800)

    def density(ax, s, color, ls="-", label=None):
        y = gaussian_kde(s)(x)
        ax.plot(x, y, color=color, ls=ls, label=label)
        ax.fill_between(x, y, color=color, alpha=0.08)
        ax.plot(np.percentile(s, [5, 95]), [0, 0], "|", ms=12, mew=2.5, color=color)
        ax.plot(np.median(s), 0.04 * ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 0.05, "^", color=color, ms=6)

    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for row, key in enumerate(("df220", "dtau220", "df440")):
        density(axs[row, 0], pse[key], "#1f4e79", label="GW250114, pSEOBNR (LVK)")
        if key in hie:
            density(axs[row, 0], hie[key], "#BA0C2F", ls="--", label="GWTC-4.0 hierarchical (LVK)")
        for k, ls in ((0.0, "-"), (6.0, "--")):
            for model, color in (("d220+221+d440", C_QNM), ("d220+221+d440_dw", C_DW)):
                r = load_ours(model).get(k)
                if r is None:
                    continue
                df, dg = r["df"], r["dg"]
                s = {"df220": np.exp(df[:, 0]) - 1, "dtau220": np.exp(-dg[:, 0]) - 1, "df440": np.exp(df[:, 2]) - 1}[key]
                density(axs[row, 1], s, color, ls=ls,
                        label=f"{'+DW, ' if model.endswith('dw') else ''}$t_>={k:.0f}\\,t_{{M_f}}$")
        for ax in axs[row]:
            ax.axvline(0, color="k", ls=":", lw=1)
            ax.set_ylim(0)
            ax.text(0.97, 0.9, labels[key], transform=ax.transAxes, ha="right", va="top",
                    bbox=dict(fc="w", ec="k"))
        axs[row, 0].set_ylabel("probability density")
    axs[0, 0].set_title("Paper's Fig. 4 (full signal, from LVK samples)", fontsize=10)
    axs[0, 1].set_title("Post-peak ringdown analogue: 220+221+440 with deviations", fontsize=10)
    axs[0, 0].legend(fontsize=7, loc="upper left")
    axs[0, 1].legend(fontsize=7, loc="upper left")
    for ax in axs[-1]:
        ax.set_xlim(-0.42, 0.42)
        ax.set_xlabel("fractional deviation")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig4.png"), dpi=150)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["fig1r", "fig1dw", "fig2r", "fig2dw", "fig4"]
    for w in which:
        {"fig1r": fig1_reproduction, "fig1dw": fig1_dw, "fig2r": lambda: fig2("reproduction"),
         "fig2dw": lambda: fig2("dw"), "fig4": fig4}[w]()
        print("done", w, flush=True)
