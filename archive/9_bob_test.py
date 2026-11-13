"""Does the PP^(1) calibration of 0_calibration.py, applied to BOB, reproduce the NR constants run by run?

For each of the 114 runs a BOB (2,2) waveform is built at the run's chi_f, as in arXiv:2610.25176 (Sec. III A, App. C):
news N = sech[(t - t_p)/tau] exp(-i m int Omega), tau = -1/Im w220, Omega = (W_QNM + W_0)/2 + (W_QNM - W_0) tanh/2,
W_0 = 0.148271 + 0.024652 chi + 0.038459 chi^3. The strain is h = -int_t^inf N dt (so h -> 0 at late times), with s measured from the BOB strain peak (the
NR convention). Each BOB strain is calibrated alone with the same five QNMs, windows and cost as the NR runs, and the
constants are compared with the per-run NR fits in results/1_calibration_fits.npz.
"""

import argparse
import importlib.util
import os
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import light_ring
from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("calibration", os.path.join(HERE, "0_calibration.py"))
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

OUT = os.path.join(HERE, "results", "9_bob_test.npz")
DT = 0.1
N_BINS = 6


def omega_0(chi):
    return 0.148271 + 0.024652 * chi + 0.038459 * chi**3


def bob(chi, m=2, s_grid=None, kind="strain"):
    """(s, y, d) for BOB at chi on s_grid. kind="strain": s from the strain peak; kind="news": the news with s from the
    news peak. d = news peak - strain peak."""
    w = bayrnr.kerr.omega(2, 2, 0, 1, chi)
    tau, W_q, W_0 = -1 / w.imag, w.real / m, omega_0(chi)
    t = np.arange(-400, 200, DT / 4)                       # news peak at t = 0; start far back so int N converges
    Omega = 0.5 * (W_q + W_0) + 0.5 * (W_q - W_0) * np.tanh(t / tau)
    N = np.exp(-1j * m * np.cumsum(Omega) * DT / 4) / np.cosh(t / tau)
    seg = 0.5 * (N[1:] + N[:-1]) * DT / 4                     # h = -int_t^inf N dt', so that h -> 0 after the ringdown
    h = -np.concatenate([np.cumsum(seg[::-1])[::-1], [0]])
    i = int(np.argmax(np.abs(h)))
    a = np.abs(h[i - 1:i + 2])
    t_h = t[i] + 0.5 * (a[0] - a[2]) / (a[0] - 2 * a[1] + a[2]) * DT / 4
    s = t - t_h if kind == "strain" else t
    y = h if kind == "strain" else N
    sg = np.arange(*cal.S_RANGE, DT) if s_grid is None else s_grid
    ys = np.interp(sg, s, y.real) + 1j * np.interp(sg, s, y.imag)
    return sg, ys, -t_h


def fit_one(chi):
    """PP^(1) calibration of BOB strain (strain-peak clock) and BOB news (news-peak clock)."""
    out = []
    for kind in ("strain", "news"):
        s, y, d = bob(chi, kind=kind)
        x = cal.calibrate([(s, y, chi)])[0]
        out.append((x, np.exp(cal.cost(x, [(s, y, chi)])), np.exp(cal.cost(None, [(s, y, chi)]))))
    return out, d


def fit_nr_news(args):
    s_n, n, chi = args
    keep = s_n >= cal.S_RANGE[0]
    return cal.calibrate([(s_n[keep], n[keep], chi)])[0]


def nr_match(args):
    """Residual fraction of NR strain against BOB strain (best complex amplitude), over [-15, 30) from the strain peak."""
    s, y, chi = args
    sb, hb, _ = bob(chi, s_grid=s)
    w = (s >= -15) & (s < 30)
    c = np.vdot(hb[w], y[w]) / np.vdot(hb[w], hb[w])
    return np.sum(np.abs(y[w] - c * hb[w]) ** 2) / np.sum(np.abs(y[w]) ** 2)


def derived(p, c):
    p = np.atleast_2d(p)
    lam = -light_ring(np.asarray(c)).imag
    return np.column_stack([p[:, 0], -p[:, 1] * lam / p[:, 2], 1 / np.sqrt(p[:, 2])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    z = np.load(os.path.join(HERE, "results", "1_calibration_data.npz"), allow_pickle=True)
    data = list(zip(z["s"], z["y"], z["chif"]))
    chi = np.array(z["chif"], dtype=float)
    nr = np.load(os.path.join(HERE, "results", "1_calibration_fits.npz"))
    assert np.allclose(nr["chif"], chi)
    news = np.load(os.path.join(HERE, "results", "7c_news_data.npz"), allow_pickle=True)
    assert list(news["runs"]) == list(z["runs"])

    if os.path.exists(OUT) and not args.refit:
        r = dict(np.load(OUT))
    else:
        with Pool(16) as pool:
            out = pool.map(fit_one, chi)
            match = np.array(pool.map(nr_match, data))
            nr_news = np.array(pool.map(fit_nr_news, [(s - d, n, c) for s, n, d, c in
                                                      zip(news["s"], news["n"], news["d"], chi)]))
        r = dict(per_run=np.array([o[0][0][0] for o in out]), res=np.array([o[0][0][1] for o in out]),
                 res_qnm=np.array([o[0][0][2] for o in out]), news_run=np.array([o[0][1][0] for o in out]),
                 news_res=np.array([o[0][1][1] for o in out]), d_bob=np.array([o[1] for o in out]), match=match,
                 nr_news_run=nr_news)
        np.savez(OUT, **r)

    edges = np.quantile(chi, np.linspace(0, 1, N_BINS + 1))
    bins = [np.flatnonzero((chi >= lo) & (chi <= hi if i == N_BINS - 1 else chi < hi))
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    print(f"NR vs BOB strain over [-15, 30): residual fraction median {np.median(r['match']):.2e}, "
          f"range {r['match'].min():.1e} to {r['match'].max():.1e}")
    print(f"news peak - strain peak: NR median {np.median(news['d']):.2f}, BOB median {np.median(r['d_bob']):.2f}")
    print(f"BOB strain residual fraction with PP: median {np.median(r['res']):.1e}; QNMs only {np.median(r['res_qnm']):.1e}")
    print(f"BOB news residual fraction with PP: median {np.median(r['news_res']):.1e}")
    panels = {"strain (strain-peak clock)": (nr["per_run"], r["per_run"]),
              "news (news-peak clock)": (r["nr_news_run"], r["news_run"])}
    D = {}
    for name, (P_nr, P_bob) in panels.items():
        D_nr, D_bob = derived(P_nr, chi), derived(P_bob, chi)
        D[name] = (D_nr, D_bob)
        print(f"\n== {name} ==")
        print(f"{'chi':>5} | {'NR a  b  g':>22} | {'BOB a  b  g':>22} | NR s* sig  | BOB s* sig | 1/|Im w220|")
        for b in bins:
            c = np.median(chi[b])
            w = bayrnr.kerr.omega(2, 2, 0, 1, c)
            pn, pb = np.median(P_nr[b], 0), np.median(P_bob[b], 0)
            dn, db = np.median(D_nr[b], 0), np.median(D_bob[b], 0)
            print(f"{c:5.2f} | {pn[0]:.3f} {pn[1]:.3f} {pn[2]:.5f} | {pb[0]:.3f} {pb[1]:.3f} {pb[2]:.5f} | "
                  f"{dn[1]:6.1f} {dn[2]:4.1f} | {db[1]:6.1f} {db[2]:4.1f} | {-1 / w.imag:4.1f}")
        for k, lab in enumerate(["alpha", "s*", "sigma"]):
            print(f"  {lab:5s}: corr(NR, BOB) {np.corrcoef(D_nr[:, k], D_bob[:, k])[0, 1]:+.2f}; corr with chi: "
                  f"NR {np.corrcoef(chi, D_nr[:, k])[0, 1]:+.2f}, BOB {np.corrcoef(chi, D_bob[:, k])[0, 1]:+.2f}")

    config = PlotConfig()
    config.apply_style()
    fig, axes = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(config.fig_width_2, 1.3 * config.fig_height * 1.5),
                             gridspec_kw=dict(hspace=0.0, wspace=0.05))
    cs = np.linspace(0, 0.99, 200)
    for col, (name, (D_nr, D_bob)) in enumerate(D.items()):
        for k, lab in enumerate([r"$\alpha$", r"$s_*\ [M]$", r"$\sigma\ [M]$"]):
            ax = axes[k, col]
            ax.scatter(chi, D_nr[:, k], s=4, color=config.colors[1], lw=0, alpha=0.7, label="NR")
            ax.scatter(chi, D_bob[:, k], s=4, color=config.color_lr, lw=0, alpha=0.7, label="BOB")
            if col == 0:
                ax.set_ylabel(lab)
        axes[2, col].plot(cs, -1 / np.array([bayrnr.kerr.omega(2, 2, 0, 1, c).imag for c in cs]), "k--", lw=0.6,
                          label=r"$1/|\mathrm{Im}\,\omega_{220}|$")
        axes[2, col].set_xlabel(r"$\chi$")
        axes[0, col].text(0.03, 0.9, name, transform=axes[0, col].transAxes, fontsize=7, va="top")
    axes[1, 0].set_ylim(-40, 5)
    axes[2, 0].set_ylim(4, 18)
    axes[0, 0].legend(frameon=False, fontsize=6, loc="lower left", ncol=2)
    axes[2, 0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.savefig("figs/9_bob_test.pdf", bbox_inches="tight")
