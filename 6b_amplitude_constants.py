"""Fig. 6 with the DW constants varied: |C_220| refitted with NSAMP draws of (alpha, beta, gamma) from a Gaussian
mixture fitted to the spin-weighted per-run calibrations (band: 16-84%), against the run's own calibration (line).
Cached in results/6b_amplitude_constants{TAG}.npz (--refit to redo)."""

from core import KIND, NOISE, SIM, TAG, dw0, load_cce   # first: one thread per worker

import os
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from plot_config import PlotConfig

T0S = np.arange(-20.0, 40.1, 1.0)
T = 100.0
QUANT = (0.16, 0.84)
NSAMP, NCOMP = 1000, 2   # NCOMP: lowest spin-weighted BIC (n = effective sample size) of 1-5 components
CACHE = f"results/6b_amplitude_constants{TAG}.npz"
Q0 = (2, 2, 0, 1)
BASE = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)]

wf = load_cce(SIM, KIND)
K = bayrnr.GPNoise.pretrained(SIM, kind=KIND, kernel=NOISE)


def c220(modes):
    """Median |C hat_220| (referred to the strain peak) at each start time."""
    fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
    content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
    return np.asarray(content.amplitudes(Q0, t_ref=0.0, quantiles=(0.5,))[0])


def run(job):
    kind, consts = job
    if kind == "q2":
        return c220(BASE + [(2, 2, 2, 1)])
    bayrnr.core.GDW = tuple(consts)    # read by dw0 and by BayRNR when the GDW terms are built
    if kind == "dw1":
        return c220(BASE + [(2, 2, "GDW")])
    w = dw0(wf.chif) / wf.Mf
    return c220(BASE + [(2, 2, w.real, w.imag)])


def gmm_samples(P, w, seed=0):
    """NSAMP draws from an NCOMP-component Gaussian mixture fitted (standardised) to the rows of P with weights w;
    sklearn takes no weights, so it is fitted to a large weighted resample of P."""
    from sklearn.mixture import GaussianMixture

    m, sd = P.mean(0), P.std(0)
    rng = np.random.default_rng(seed)
    X = (P[rng.choice(len(P), 20000, p=w / w.sum())] - m) / sd
    g = GaussianMixture(NCOMP, n_init=5, reg_covar=1e-2, random_state=seed).fit(X)
    return m + sd * g.sample(NSAMP)[0]


if __name__ == "__main__":
    z = np.load(f"results/0_calibration_fits_{KIND}.npz")
    own = [k for k, r in enumerate(map(str, z["runs"])) if "CCE" in r and r.endswith(SIM)][0]
    if os.path.exists(CACHE) and "--refit" not in sys.argv:
        c1, c0, own1, own0, q2 = (np.load(CACHE)[k] for k in ("dw1", "dw0", "own1", "own0", "q2"))
    else:
        S = gmm_samples(z["per_run"], z["weights"])
        jobs = ([("dw1", c) for c in S] + [("dw0", c) for c in S]
                + [("dw1", z["per_run"][own]), ("dw0", z["per_run"][own]), ("q2", None)])
        with Pool(8) as pool:
            out = pool.map(run, jobs, chunksize=1)
        c1, c0, (own1, own0, q2) = np.array(out[:NSAMP]), np.array(out[NSAMP:2 * NSAMP]), out[-3:]
        np.savez(CACHE, dw1=c1, dw0=c0, own1=own1, own0=own0, q2=q2, samples=S, t0=T0S)

    config = PlotConfig()
    config.apply_style()
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
    ax.plot(T0S, q2, color=config.colors[2], label=r"$+\,(2,2,2)$")
    bands = {}
    for name, all_, line, colour in ((r"$+\,\mathrm{DW}\,(\gamma = 0)$", c0, own0, config.color_lr),
                                     (r"$+\,\mathrm{DW}$", c1, own1, config.color_dw)):
        lo, hi = np.nanquantile(all_, QUANT, axis=0)
        bands[name] = hi
        ax.fill_between(T0S, lo, hi, color=colour, alpha=0.3, lw=0)
        ax.plot(T0S, line, color=colour, label=name)
        for t in (-20, -10, 0, 10, 20):
            i = np.flatnonzero(T0S == t)[0]
            print(f"{name:26s} t0 = {t:+3d}: own {line[i]:.3f}, 16-84% [{lo[i]:.3f}, {hi[i]:.3f}]")
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel(r"$|\hat{C}_{(2,2,0)}|$")
    ax.set_xlim(T0S[0], T0S[-1])
    legend = ax.legend(frameon=False, title=r"$(2,2,0) + (2,2,1) + (3,2,0)$", fontsize=7, title_fontsize=7,
                       handlelength=1.4, loc="upper center", ncol=3, columnspacing=1.0, borderaxespad=0.3)
    fig.canvas.draw()
    frac = legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.03
    y_lo, y_data = 0.1, max(*(np.nanmax(h) for h in bands.values()), np.nanmax(q2))
    ax.set_ylim(y_lo, y_lo + (y_data - y_lo) / frac)
    fig.savefig(f"figs/6b_amplitude_constants{TAG}.pdf", bbox_inches="tight")
