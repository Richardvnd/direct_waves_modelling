"""Fig. 6 with the PP constants varied: the (2,2,0) amplitude |C hat| against start time for (2,2,0) + (2,2,1) + (3,2,0)
plus PP^(0) or PP^(1), with (alpha, beta, gamma) on a grid spanning the spread of the per-run news calibrations
(spin-weighted 16th-84th percentiles of results/0_calibration_fits_news.npz, per_run). Shaded: the range of the median
|C hat| over the grid (PP^(0) depends on alpha, beta only); lines: the calibrated constants (bayrnr.core.GDW); (2,2,2)
for reference. Same data and noise model as 6_amplitude_stability.py. Cached in results/6b_amplitude_constants{TAG}.npz
(--refit to redo); writes figs/6b_amplitude_constants{TAG}.pdf."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import itertools
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring, load_cce
from plot_config import PlotConfig
from variant import NOISE, SIM, TAG

T0S = np.arange(-20.0, 40.1, 1.0)
T = 100.0
NGRID = 5
QUANT = (0.16, 0.84)
CACHE = f"results/6b_amplitude_constants{TAG}.npz"
Q0 = (2, 2, 0, 1)
BASE = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)]
CAL = tuple(bayrnr.core.GDW)

wf = load_cce(SIM, "news")
K = bayrnr.GPNoise.pretrained(SIM, kind="news", kernel=NOISE)


def grid():
    """(alpha, beta, gamma) values: NGRID points between the spin-weighted QUANT quantiles of the per-run news fits."""
    z = np.load("results/0_calibration_fits_news.npz")
    P, w = z["per_run"], z["weights"]

    def wq(x, q):
        i = np.argsort(x)
        return np.interp(q, np.cumsum(w[i]) / w.sum(), x[i])

    return [np.linspace(wq(P[:, k], QUANT[0]), wq(P[:, k], QUANT[1]), NGRID) for k in range(3)]


def c220(modes):
    """Median |C hat_220| (referred to the strain peak) at each start time."""
    fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
    content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
    return np.asarray(content.amplitudes(Q0, t_ref=0.0, quantiles=(0.5,))[0])


def run(job):
    kind, consts = job
    if kind == "pp1":
        bayrnr.core.GDW = tuple(consts)    # read by BayRNR when the GDW terms are built
        return c220(BASE + [(2, 2, "GDW")])
    if kind == "pp0":
        a, b, _ = consts
        w = (a * light_ring(wf.chif).real + 1j * b * light_ring(wf.chif).imag) / wf.Mf
        return c220(BASE + [(2, 2, w.real, w.imag)])
    return c220(BASE + [(2, 2, 2, 1)])


if __name__ == "__main__":
    A, B, G = grid()
    print("grid: alpha %.4f-%.4f, beta %.4f-%.4f, gamma %.5f-%.5f; calibrated %s" % (A[0], A[-1], B[0], B[-1], G[0], G[-1], CAL))
    if os.path.exists(CACHE) and "--refit" not in sys.argv:
        z = np.load(CACHE)
        pp1, pp0, cal1, cal0, q2 = z["pp1"], z["pp0"], z["cal1"], z["cal0"], z["q2"]
    else:
        jobs = ([("pp1", c) for c in itertools.product(A, B, G)] + [("pp0", (a, b, 0.0)) for a, b in itertools.product(A, B)]
                + [("pp1", CAL), ("pp0", CAL), ("q2", None)])
        with Pool(8) as pool:
            out = pool.map(run, jobs, chunksize=1)
        n1, n0 = NGRID ** 3, NGRID ** 2
        pp1, pp0 = np.array(out[:n1]), np.array(out[n1:n1 + n0])
        cal1, cal0, q2 = out[-3:]
        np.savez(CACHE, pp1=pp1, pp0=pp0, cal1=cal1, cal0=cal0, q2=q2, alpha=A, beta=B, gamma=G, t0=T0S)

    config = PlotConfig()
    config.apply_style()
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
    ax.plot(T0S, q2, color=config.colors[2], label=r"$+\,(2,2,2)$")
    for name, band, line, colour in ((r"$+\,\mathrm{PP}^{(0)}$", pp0, cal0, config.color_lr),
                                     (r"$+\,\mathrm{PP}^{(1)}$", pp1, cal1, config.color_bounce)):
        ax.fill_between(T0S, band.min(0), band.max(0), color=colour, alpha=0.3, lw=0)
        ax.plot(T0S, line, color=colour, label=name)
        for t in (-20, -10, 0, 10, 20):
            i = np.flatnonzero(T0S == t)[0]
            print(f"{name:26s} t0 = {t:+3d}: calibrated {line[i]:.3f}, grid range [{band[:, i].min():.3f}, {band[:, i].max():.3f}]")
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel(r"$|\hat{C}_{(2,2,0)}|$")
    ax.set_xlim(T0S[0], T0S[-1])
    legend = ax.legend(frameon=False, title=r"$(2,2,0) + (2,2,1) + (3,2,0)$", fontsize=7, title_fontsize=7,
                       handlelength=1.4, loc="upper center", ncol=3, columnspacing=1.0, borderaxespad=0.3)
    fig.canvas.draw()
    frac = legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.03
    y_lo, y_data = 0.1, max(np.nanmax(pp0.max(0)), np.nanmax(pp1.max(0)), np.nanmax(q2))
    ax.set_ylim(y_lo, y_lo + (y_data - y_lo) / frac)
    fig.savefig(f"figs/6b_amplitude_constants{TAG}.pdf", bbox_inches="tight")
