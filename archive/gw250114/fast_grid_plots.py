"""Remnant mass and spin from the grid fits of fast_grid.py: Fig. 9 of arXiv:2509.08099, and the start-time scan.

    fast_grid_plots.py

figs/fig9_fast.png: 90% regions of (1+z) M_f and chi_f for the Fig. 9 fits (220 at 11 t_M, 220+221 at 6, 220+221+222
at 3), from the grid, LVK's ringdown NUTS runs (what the grid reproduces), LVK's pyRing runs (what Fig. 9 shows) and the
IMR analysis; the same fits with the direct-wave term; and all three QNM contents at t0 = 0, with and without it.
figs/early_times.png: the competing models from before the peak to t0 = 10 t_M: M, chi, the IMR credible level, the
90% area and the log evidence relative to 220+221 (every model has the same data and normalised priors).
figs/mchi_scan.png: for each QNM content, the M and chi posteriors against start time with and without the term, the
credible level at which the IMR median sits (lower is better), and the log Bayes factor for the term.
figs/overtones.png: overtone-only models 220+221 ... 220+...+227 against 220+221 + DW and 220+221+222 + DW: M, chi, the
IMR credible level and ln Z relative to 220+221, against start time.
figs/fig9_early.png: Fig. 9 for 220+221+222 and 220+221+222 + DW at t0 = K9_START ... 10 t_M in steps of 5, with IMR.
Also prints the grid against the NUTS reruns (rerun.py) where both exist.
"""

import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, "lvk_release", "TGR_companion_S250114ax_results")
GRID = os.path.join(HERE, "results", "grid")
NUTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
MODELS = ["220", "220+221", "220+221+222", "220+440"]
OVERTONES = ["+".join(f"22{i}" for i in range(n + 1)) for n in range(1, 8)]
K9_START, K9_STOP = -20, 10                     # Fig. 9 start times: earliest with IMR inside the 222 + DW 90% region
FIG9 = [("220", 11, "#2471a3"), ("220+221", 6, "#c2549d"), ("220+221+222", 3, "#26a69a")]
PYRING_TAG = {"220": "220", "220+221": "221", "220+221+222": "222"}
LVK_DIRS = {"220": "220/start0M_stop30M_step1M_T0.6s_ds4_PSDsrate4kHz",
            "220+221": "220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz",
            "220+221+222": "220+221+222/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz_high_a_scale_max"}
T0_REF, T_M = 1420878141.235932112, 68.4089747 * 4.925490947641267e-06
K_EARLY = 0
C_QNM, C_DW = "#1f4e79", "#d35400"
M_LIM, CHI_LIM = (55, 85), (0.35, 1.0)
os.makedirs(FIGS, exist_ok=True)


def load(model, dw):
    out = {}
    for path in glob.glob(os.path.join(GRID, model + ("_dw" if dw else ""), "t*.npz")):
        d = np.load(path)
        out[float(os.path.basename(path)[1:-4])] = (d["M"], d["chi"], d["logp"])
    return dict(sorted(out.items()))


def normalised(logp):
    p = np.exp(logp - logp.max())
    return p / p.sum()


def hpd_threshold(p, q=0.9):
    s = np.sort(p.ravel())[::-1]
    return s[np.searchsorted(np.cumsum(s), q)]


def level_at(M, chi, p, point):
    """Credible level of the highest-density region whose boundary passes through `point`."""
    val = RegularGridInterpolator((M, chi), p, bounds_error=False, fill_value=0.0)(point)
    return float(p[p > val].sum())


def summary(M, chi, p):
    pm, pc = p.sum(1), p.sum(0)
    q = lambda x, w: np.interp([0.05, 0.5, 0.95], np.cumsum(w) - w / 2, x)
    return q(M, pm), q(chi, pc)


def imr():
    with h5py.File(os.path.join(REL, "gw250114_bilby/bilby-NRSur7dq4_prod/pesummary/samples/posterior_samples.h5")) as f:
        d = f["bilby-NRSur7dq4_prod/posterior_samples"]
        return np.asarray(d["final_mass"]), np.asarray(d["final_spin"])


def pyring(model, k):
    f = os.path.join(REL, "gw250114_pyring_results", "GW250114",
                     f"GW250114A_NRSur7dq4HighFCalDownloadedDataExternalCustomPSDs_Kerr_{PYRING_TAG[model]}_{k:d}M"
                     "_weighted_posterior", "Nested_sampler", "posterior.dat")
    d = pd.DataFrame(np.genfromtxt(f, names=True))
    return d["Mf"].values, d["af"].values


def lvk_ringdown(model, k):
    for path in glob.glob(os.path.join(REL, "gw250114_ringdown_results", "results", LVK_DIRS[model], "engine", "*",
                                       "result.nc")):
        if abs(float(os.path.basename(os.path.dirname(path))) - (T0_REF + k * T_M)) < 1e-6:
            with h5py.File(path) as f:
                return f["posterior"]["m"][:].ravel(), f["posterior"]["chi"][:].ravel()


def kde_contour(ax, x, y, q=0.9, **kw):
    """The q region of a 2-D KDE of samples (seaborn's kdeplot(levels=[1 - q]), as the LVK notebook does)."""
    kde = gaussian_kde(np.vstack([x, y]))
    X, Y = np.meshgrid(np.linspace(*M_LIM, 150), np.linspace(*CHI_LIM, 150), indexing="ij")
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    return ax.contour(X, Y, Z, levels=[hpd_threshold(Z / Z.sum(), q) * Z.sum()], **kw)


def grid_contour(ax, M, chi, logp, q=0.9, **kw):
    p = normalised(logp)
    return ax.contour(M, chi, p.T, levels=[hpd_threshold(p, q)], **kw)


def fig9(res, imr_m, imr_c):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True)
    for ax in axs:
        kde_contour(ax, imr_m, imr_c, colors="k", linewidths=1.5)
        ax.plot([], [], "k-", label="IMR")
    for model, k, c in FIG9:
        M, chi, lp = res[model, False][k]
        grid_contour(axs[0], M, chi, lp, colors=c, linewidths=1.8)
        kde_contour(axs[0], *lvk_ringdown(model, k), colors=c, linewidths=1.0, linestyles=":")
        kde_contour(axs[0], *pyring(model, k), colors=c, linewidths=1.0, linestyles="--")
        axs[0].plot([], [], color=c, label=rf"{model}, $t_0 = {k}\,t_M$")
        grid_contour(axs[1], M, chi, lp, colors=c, linewidths=0.8, alpha=0.45)
        M, chi, lp = res[model, True][k]
        grid_contour(axs[1], M, chi, lp, colors=c, linewidths=1.8)
        axs[1].plot([], [], color=c, label=rf"{model} + DW, $t_0 = {k}\,t_M$")
        for dw, lw, alpha in ((False, 0.8, 0.45), (True, 1.8, 1.0)):
            M, chi, lp = res[model, dw][K_EARLY]
            grid_contour(axs[2], M, chi, lp, colors=c, linewidths=lw, alpha=alpha)
        axs[2].plot([], [], color=c, label=f"{model} + DW")
    axs[0].plot([], [], "0.4", ls="-", lw=1.8, label="grid (this work)")
    axs[0].plot([], [], "0.4", ls=":", lw=1.0, label="LVK ringdown (NUTS)")
    axs[0].plot([], [], "0.4", ls="--", lw=1.0, label="LVK pyRing (Fig. 9)")
    for ax in axs[1:]:
        ax.plot([], [], "0.4", lw=0.8, alpha=0.45, label="without DW")
    axs[0].set_title("Fig. 9 reproduction: QNMs only")
    axs[1].set_title("Fig. 9 start times, with the direct-wave term")
    axs[2].set_title(rf"all at $t_0 = {K_EARLY}\,t_M$ (the peak), with the direct-wave term")
    for ax in axs:
        ax.set_xlim(*M_LIM); ax.set_ylim(*CHI_LIM)
        ax.set_xlabel(r"$(1+z)\,M_f\ [M_\odot]$")
        ax.legend(loc="lower right", fontsize=8.5)
    axs[0].set_ylabel(r"$\chi_f$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig9_fast.png"), dpi=150)


def scan(res, imr_m, imr_c):
    point = (np.median(imr_m), np.median(imr_c))
    fig, axs = plt.subplots(len(MODELS), 4, figsize=(15, 2.6 * len(MODELS)), sharex=True)
    rows = []
    for r, model in enumerate(MODELS):
        for dw, c, dx in ((False, C_QNM, -0.12), (True, C_DW, 0.12)):
            ks, sm, sc, lv, Z = [], [], [], [], []
            for k, (M, chi, lp) in res[model, dw].items():
                p = normalised(lp)
                qm, qc = summary(M, chi, p)
                ks.append(k); sm.append(qm); sc.append(qc); lv.append(level_at(M, chi, p, point))
                Z.append(np.logaddexp.reduce(lp.ravel()))
            ks, sm, sc = np.array(ks), np.array(sm), np.array(sc)
            label = model + (" + DW" if dw else "")
            for ax, s in ((axs[r, 0], sm), (axs[r, 1], sc)):
                ax.errorbar(ks + dx, s[:, 1], [s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]], fmt="o", ms=3, color=c,
                            lw=1, label=label)
            axs[r, 2].plot(ks, lv, "o-", ms=3, color=c, lw=1, label=label)
            if dw:
                logZ_dw = np.array(Z)
            else:
                logZ = np.array(Z)
            for k, m, ch, l in zip(ks, sm, sc, lv):
                rows.append(dict(model=model, dw=dw, k=k, M=m[1], M_lo=m[0], M_hi=m[2], chi=ch[1], chi_lo=ch[0],
                                 chi_hi=ch[2], imr_level=l))
        axs[r, 3].plot(ks, logZ_dw - logZ, "o-", ms=3, color="0.25", lw=1)
        axs[r, 3].axhline(0, color="0.6", lw=0.8)
        for ax, (lo, hi) in ((axs[r, 0], np.percentile(imr_m, [5, 95])), (axs[r, 1], np.percentile(imr_c, [5, 95]))):
            ax.axhspan(lo, hi, color="0.85", zorder=-10, lw=0)
        axs[r, 2].axhline(0.9, color="0.6", lw=0.8, ls=":")
        axs[r, 0].set_ylabel(f"{model}\n" + r"$(1+z)M_f\ [M_\odot]$")
        axs[r, 0].set_ylim(45, 100); axs[r, 1].set_ylim(0.0, 1.0); axs[r, 2].set_ylim(0, 1)
        axs[r, 0].legend(loc="upper right", fontsize=8)
    axs[0, 0].set_title("mass (median, 90%; grey: IMR 90%)")
    axs[0, 1].set_title(r"spin $\chi_f$")
    axs[0, 2].set_title("IMR median inside the X% region")
    axs[0, 3].set_title(r"$\ln\,\mathcal{B}$ (DW vs. none)")
    for ax in axs[-1]:
        ax.set_xlabel(r"$t_0 - t_\mathrm{peak}\ [t_M]$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "mchi_scan.png"), dpi=150)
    return pd.DataFrame(rows)


EARLY = [("220", False, "#9e9e9e", "--"), ("220", True, "#d35400", "-"), ("220+221", False, "#1f4e79", "-"),
         ("220+221", True, "#1f4e79", "--"), ("220+221+222", False, "#26a69a", "-"),
         ("220+221+222", True, "#26a69a", "--")]
K_RANGE = (-60, 10)


def early(res, imr_m, imr_c):
    point = (np.median(imr_m), np.median(imr_c))
    fig, axs = plt.subplots(5, 1, figsize=(9, 15), sharex=True)
    ref = {k: np.logaddexp.reduce(lp.ravel()) for k, (_, _, lp) in res["220+221", False].items()}
    rows = []
    for i, (model, dw, c, ls) in enumerate(EARLY):
        label = model + (" + DW" if dw else "")
        ks, sm, sc, lv, area, Z = [], [], [], [], [], []
        for k, (M, chi, lp) in res[model, dw].items():
            if not K_RANGE[0] <= k <= K_RANGE[1]:
                continue
            p = normalised(lp)
            qm, qc = summary(M, chi, p)
            ks.append(k); sm.append(qm); sc.append(qc); lv.append(level_at(M, chi, p, point))
            area.append((p >= hpd_threshold(p)).sum() * (M[1] - M[0]) * (chi[1] - chi[0]))
            Z.append(np.logaddexp.reduce(lp.ravel()) - ref[k])
            rows.append(dict(model=label, k=k, M=qm[1], chi=qc[1], imr_level=lv[-1], area=area[-1], lnZ=Z[-1]))
        ks, sm, sc = np.array(ks), np.array(sm), np.array(sc)
        dx = (i - 2.5) * 0.11
        for ax, q in ((axs[0], sm), (axs[1], sc)):
            ax.errorbar(ks + dx, q[:, 1], [q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=2.5, lw=0.8, color=c,
                        mfc="white" if ls == "--" else c, label=label)
        for ax, q in ((axs[2], lv), (axs[3], area), (axs[4], Z)):
            ax.plot(ks, q, ls=ls, marker="o", ms=2.5, lw=1.1, color=c, label=label)
    for ax, (lo, hi) in ((axs[0], np.percentile(imr_m, [5, 95])), (axs[1], np.percentile(imr_c, [5, 95]))):
        ax.axhspan(lo, hi, color="0.85", zorder=-10, lw=0)
    for ax in axs:
        ax.axvline(0, color="0.7", lw=0.8, zorder=-5)
    axs[2].axhline(0.9, color="0.6", lw=0.8, ls=":")
    axs[4].axhline(0, color="0.6", lw=0.8)
    axs[0].set_ylim(45, 100); axs[1].set_ylim(0, 1); axs[2].set_ylim(0, 1.02); axs[4].set_ylim(-25, 15)
    axs[0].set_ylabel(r"$(1+z)M_f\ [M_\odot]$ (90%)")
    axs[1].set_ylabel(r"$\chi_f$ (90%)")
    axs[2].set_ylabel("IMR median inside\nthe X% region")
    axs[3].set_ylabel(r"90% area [$M_\odot \times \chi_f$]")
    axs[4].set_ylabel(r"$\ln Z - \ln Z_{220+221}$")
    axs[4].set_xlabel(r"$t_0 - t_\mathrm{peak}\ [t_M]$")
    axs[0].legend(loc="upper left", ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "early_times.png"), dpi=150)
    return pd.DataFrame(rows)


def stats(M, chi, lp, point):
    p = normalised(lp)
    qm, qc = summary(M, chi, p)
    return dict(M=qm, chi=qc, level=level_at(M, chi, p, point), lnZ=np.logaddexp.reduce(lp.ravel()))


def overtones(res, imr_m, imr_c):
    """Can more overtones do what the term does? Overtone-only models against the two DW models."""
    point = (np.median(imr_m), np.median(imr_c))
    ref = {k: np.logaddexp.reduce(lp.ravel()) for k, (_, _, lp) in res["220+221", False].items()}
    curves = [(m, False, plt.cm.Blues(0.35 + 0.65 * i / (len(OVERTONES) - 1)), "-", f"220...22{i + 1}")
              for i, m in enumerate(OVERTONES)]
    curves += [("220+221", True, C_DW, "--", "220+221 + DW"), ("220+221+222", True, "#8e24aa", "--", "220+221+222 + DW")]
    ks_all = sorted(k for k in res[OVERTONES[-1], False] if k in ref)
    fig, axs = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    rows = []
    for i, (model, dw, c, ls, label) in enumerate(curves):
        st = {k: stats(*res[model, dw][k], point) for k in ks_all if k in res[model, dw]}
        ks = np.array(sorted(st))
        dx = (i - len(curves) / 2) * 0.35
        for ax, key in ((axs[0], "M"), (axs[1], "chi")):
            q = np.array([st[k][key] for k in ks])
            ax.errorbar(ks + dx, q[:, 1], [q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=3, lw=1, color=c,
                        mfc="white" if dw else c, label=label)
        axs[2].plot(ks, [st[k]["level"] for k in ks], ls=ls, marker="o", ms=3, color=c, label=label)
        axs[3].plot(ks, [st[k]["lnZ"] - ref[k] for k in ks], ls=ls, marker="o", ms=3, color=c, label=label)
        rows += [dict(model=label, k=k, M=st[k]["M"][1], level=st[k]["level"], lnZ=st[k]["lnZ"] - ref[k]) for k in ks]
    for ax, (lo, hi) in ((axs[0], np.percentile(imr_m, [5, 95])), (axs[1], np.percentile(imr_c, [5, 95]))):
        ax.axhspan(lo, hi, color="0.85", zorder=-10, lw=0)
    axs[2].axhline(0.9, color="0.6", lw=0.8, ls=":")
    axs[3].axhline(0, color="0.6", lw=0.8)
    axs[0].set_ylabel(r"$(1+z)M_f\ [M_\odot]$ (90%)"); axs[1].set_ylabel(r"$\chi_f$ (90%)")
    axs[2].set_ylabel("IMR median inside\nthe X% region"); axs[3].set_ylabel(r"$\ln Z - \ln Z_{220+221}$")
    axs[0].set_ylim(45, 100); axs[1].set_ylim(0, 1); axs[2].set_ylim(0, 1.02)
    axs[3].set_xlabel(r"$t_0 - t_\mathrm{peak}\ [t_M]$")
    axs[0].legend(ncols=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "overtones.png"), dpi=150)
    return pd.DataFrame(rows)


def fig9_early(res, imr_m, imr_c):
    ks = list(range(K9_START, K9_STOP + 1, 5))
    cmap = plt.cm.viridis
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    for ax, dw, title in zip(axs, (False, True), ("220+221+222", "220+221+222 + DW")):
        kde_contour(ax, imr_m, imr_c, colors="k", linewidths=1.5)
        ax.plot([], [], "k-", lw=1.5, label="IMR")
        for i, k in enumerate(ks):
            c = cmap(0.92 * i / max(len(ks) - 1, 1))
            grid_contour(ax, *res["220+221+222", dw][k], colors=[c], linewidths=1.6)
            ax.plot([], [], color=c, lw=1.6, label=rf"$t_0 = {k:+d}\,t_M$" if k else r"$t_0 = 0$")
        ax.set_title(title)
        ax.set_xlim(50, 100); ax.set_ylim(0.3, 1.0)
        ax.set_xlabel(r"$(1+z)\,M_f\ [M_\odot]$")
        ax.legend(loc="lower right", fontsize=8.5)
    axs[0].set_ylabel(r"$\chi_f$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig9_early.png"), dpi=150)


def against_nuts(res):
    print("grid vs. NUTS reruns (median M, chi):")
    for model in ("220+221", "220+221+222"):
        for dw in (False, True):
            for path in sorted(glob.glob(os.path.join(NUTS, model + ("_dw" if dw else ""), "t*.npz"))):
                k = float(os.path.basename(path)[1:-4])
                if k not in res[model, dw]:
                    continue
                d = np.load(path)
                qm, qc = summary(*res[model, dw][k][:2], normalised(res[model, dw][k][2]))
                print(f"  {model + (' + DW' if dw else ''):17s} t0 = {k:4g}: grid {qm[1]:6.2f} {qc[1]:.3f}   "
                      f"NUTS {np.median(d['m']):6.2f} {np.median(d['chi']):.3f}")


if __name__ == "__main__":
    res = {(m, dw): load(m, dw) for m in MODELS + OVERTONES for dw in (False, True)}
    imr_m, imr_c = imr()
    print(f"IMR: (1+z) M_f = {np.median(imr_m):.2f}, chi_f = {np.median(imr_c):.3f}")
    against_nuts(res)
    fig9(res, imr_m, imr_c)
    table = scan(res, imr_m, imr_c)
    etab = early(res, imr_m, imr_c)
    pd.set_option("display.width", 250)
    for col in ("lnZ", "imr_level", "area"):
        print(col); print(etab.pivot_table(index="k", columns="model", values=col).round(2).to_string())
    pd.set_option("display.width", 200)
    print(table.pivot_table(index="k", columns=["model", "dw"], values="imr_level").round(2))
    otab = overtones(res, imr_m, imr_c)
    for col in ("M", "level", "lnZ"):
        print(col); print(otab.pivot_table(index="k", columns="model", values=col).round(2).to_string())
    fig9_early(res, imr_m, imr_c)
    print("Saved -> figs/fig9_fast.png, figs/mchi_scan.png, figs/early_times.png, figs/overtones.png, figs/fig9_early.png")
