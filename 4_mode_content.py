"""Fig. 1 of arXiv:2510.13954 (QNM content of CCE:0010 against start time) on the strain, with the zeroth- and first-order
prompt parts PP^(0) (a damped sinusoid at omega^(0)_PP) and PP^(1) ("GDW" in the code) among the candidates, fitting and showing
the (2,2) spherical mode only.
Pass --prune to prune the selected models, --replot to replot the cached selection."""

import os
import pickle
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import load_cce, pp0
from bayrnr.content import PALETTE, SPECIAL_COLOUR
from plot_config import PlotConfig

PRUNE = "--prune" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
T0S = np.arange(-20.0, 60.1, 1.0) if not ARGS else np.array(ARGS, float)
SUFFIX = "_prune" if PRUNE else ""
T, THRESHOLD, N_MAX = 100.0, 0.9999, 6
SPH = [(2, 2)]


wf = load_cce("0010", "strain")
K = bayrnr.GPNoise.pretrained("0010", kind="strain")

w0 = pp0(wf.chif) / wf.Mf       # custom frequencies are in data units
INITIAL = [(*lm, 0, 1) for lm in SPH]
PP0, PP1 = (2, 2, w0.real, w0.imag), (2, 2, "GDW")
QNM_COLOUR = PALETTE[0]          # BayRNR's colour for the l = 2 group
CANDIDATES = ([(*lm, n, 1) for lm in SPH for n in range(1, N_MAX + 1)]
              + [(*lm, n, -1) for lm in SPH for n in range(N_MAX + 1)]
              + SPH + [PP0, PP1])


def select(t0):
    res = bayrnr.select(wf, CANDIDATES, t0, T, modes=INITIAL, K=K, spherical_modes=SPH, threshold=THRESHOLD,
                        candidate_type="prograde_sequential", n_max=N_MAX, prune=PRUNE, progress_bar=False)
    print(f"t0 = {t0:g}: {[str(bayrnr.parse_mode(m)) for m in res.modes if m not in INITIAL]}", flush=True)
    return res


def plot(t0, rows, presence, mirror, p_values, path):
    """The mode-content figure of arXiv:2510.13954 for the (2,2) sector: one row per term (bars where selected; hatched
    where the mirror overtone is also selected), grey where the final fit's p-value exceeds 0.9."""
    config = PlotConfig()
    config.apply_style()
    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    dt = np.median(np.diff(t0)) if len(t0) > 1 else 1.0
    for y, (label, present, hatched) in enumerate(zip(rows, presence, mirror)):
        n = int(label.strip("$").split("=")[1]) if label.startswith("$n =") else None
        colour, alpha = (QNM_COLOUR, max(1 - 0.12 * n, 0.1)) if n is not None else (SPECIAL_COLOUR, 1.0)
        for h in (False, True):
            on = present & (hatched == h)
            edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            segs = [(t0[a] - dt / 2, t0[b - 1] - t0[a] + dt) for a, b in zip(edges[::2], edges[1::2])]
            ax.broken_barh(segs, (y - 0.3, 0.6), facecolors=colour, alpha=alpha, edgecolor="none",
                           hatch="///////" if h else None)
    above = np.flatnonzero(p_values > 0.9)
    if above.size:
        ax.axvspan(t0[0] - dt / 2, t0[min(above[-1] + 1, len(t0) - 1)] - dt / 2, color="grey", alpha=0.2, lw=0, zorder=0)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="y", direction="out", right=False, length=2)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(t0[0] - dt / 2, t0[-1] + dt / 2)
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel(r"$(2,2,n)$")
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    cache = f"results/4_mode_content{SUFFIX}.pkl"
    if "--replot" in sys.argv and os.path.exists(cache):
        content = pickle.load(open(cache, "rb"))
    else:
        with Pool(min(len(T0S), 16)) as pool:
            content = bayrnr.ModeContent(pool.map(select, T0S))
        pickle.dump(content, open(cache, "wb"))
    print(content.table())

    # rows: prograde overtones selected at any t0, then PP^(0) and PP^(1); the unselected constant is left out
    selected = {tuple(m) for m in content.modes}
    qnms = [(2, 2, n, 1) for n in range(N_MAX + 1) if (2, 2, n, 1) in selected or n == 0]
    extras = [(m, name) for m, name in [(PP0, r"$\mathrm{PP}^{(0)}$"), (PP1, r"$\mathrm{PP}^{(1)}$")] if bayrnr.parse_mode(m).label in selected]
    modes = qnms + [m for m, _ in extras]
    rows = [f"$n = {m[2]}$" for m in qnms] + [name for _, name in extras]
    presence = content.presence(modes)
    mirror = np.zeros_like(presence)
    mirror[: len(qnms)] = content.presence([(2, 2, m[2], -1) for m in qnms])
    plot(content.t0, rows, presence, mirror, content.p_values, f"figs/4_mode_content{SUFFIX}.pdf")

    # (2,2) QNMs, PP^(0) and PP^(1): |C| referred to the peak (t = 0), median and 90% band, where selected
    _, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_prop_cycle(color=plt.cm.tab20.colors)   # more modes than the default 10 colours
    content.plot_amplitudes([m for m in content.modes if bayrnr.parse_mode(m).ell_m == (2, 2)], t_ref=0.0, ax=ax)
    ax.figure.savefig(f"figs/4_amplitudes_22{SUFFIX}.png", dpi=300, bbox_inches="tight")
