"""QNM content of the CCE:0001 (2,2) news (by default; variant.py) against start time (as Fig. 1 of arXiv:2510.13954), with the zeroth- and
first-order prompt parts PP^(0) (a damped sinusoid at omega^(0)_PP) and PP^(1) ("GDW" in the code), and (3,2,0)+-, which
mixes into the (2,2) spherical mode, among the candidates; pretrained white-noise (WN) model; fitting and showing the (2,2) spherical
mode only. PP constants: bayrnr.core.GDW. The selection is cached in results/5_mode_content{TAG}.json (pass --refit to redo it)."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import json
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import load_cce, pp0
from bayrnr.content import PALETTE, SPECIAL_COLOUR
from plot_config import PlotConfig

from variant import NOISE, SIM, TAG   # CCE:0001, WN noise; PP_SIM, PP_NOISE overrides (variant.py)
T0S = np.arange(0.0, 60.1, 1.0)
T, THRESHOLD, N_MAX = 100.0, 0.9999, 6
LOOK_ELSEWHERE = False           # the best of k candidates must pass threshold**(1/k)
PRUNE = False                    # backward step: drop terms no longer significant in the selected model
SPH = [(2, 2)]
CACHE = f"results/5_mode_content{TAG}.json"

wf = load_cce(SIM, "news")
K = bayrnr.GPNoise.pretrained(SIM, kind="news", kernel=NOISE)

w0 = pp0(wf.chif) / wf.Mf       # custom frequencies are in data units
INITIAL = [(2, 2, 0, 1)]         # the fundamental mode is always in the model
PP0, PP1 = (2, 2, w0.real, w0.imag), (2, 2, "GDW")
QNM_COLOUR = PALETTE[0]          # BayRNR's colour for the l = 2 group
CANDIDATES = ([(*lm, n, 1) for lm in SPH for n in range(1, N_MAX + 1)]
              + [(*lm, n, -1) for lm in SPH for n in range(N_MAX + 1)]
              + SPH + [PP0, PP1] + [(3, 2, 0, 1), (3, 2, 0, -1)])


def select(t0):
    """Selected terms (in order of selection) and the final p-value at one start time."""
    res = bayrnr.select(wf, CANDIDATES, t0, T, modes=INITIAL, K=K, spherical_modes=SPH, threshold=THRESHOLD,
                        candidate_type="prograde_sequential", n_max=N_MAX, prune=PRUNE,
                        look_elsewhere=LOOK_ELSEWHERE, progress_bar=False)
    print(f"t0 = {t0:g}: {[str(bayrnr.parse_mode(m)) for m in res.modes if m not in INITIAL]}", flush=True)
    return [bayrnr.parse_mode(m).label for m in res.modes], float(bayrnr.ModeContent([res]).p_values[0])


def majority(x):
    """3-point majority filter along t0 (edges padded): fills one-sample gaps and drops one-sample blips, which come from
    terms sitting at the significance threshold."""
    x = np.asarray(x, bool)
    pad = np.concatenate([x[..., :1], x, x[..., -1:]], axis=-1).astype(int)
    return pad[..., :-2] + pad[..., 1:-1] + pad[..., 2:] >= 2


def plot(t0, rows, presence, mirror, p_values, path):
    """The mode-content figure of arXiv:2510.13954 for the (2,2) sector: one row per term (bars where selected; hatched
    where the mirror overtone is also selected), grey where the final fit's p-value exceeds 0.9."""
    config = PlotConfig()
    config.apply_style()
    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    dt = np.median(np.diff(t0)) if len(t0) > 1 else 1.0
    presence, mirror = majority(presence), majority(mirror)
    for y, (label, present, hatched) in enumerate(zip(rows, presence, mirror)):
        n = int(label.strip("$").split("=")[1]) if label.startswith("$n =") else None
        colour, alpha = ((QNM_COLOUR, max(1 - 0.12 * n, 0.1)) if n is not None else
                         (PALETTE[1], 1.0) if label == "$(3,2,0)$" else (SPECIAL_COLOUR, 1.0))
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
    if os.path.exists(CACHE) and "--refit" not in sys.argv:
        sel = json.load(open(CACHE))
    else:
        with Pool(8) as pool:
            sel = pool.map(select, T0S)
        with open(CACHE, "w") as f:
            json.dump(sel, f)
    labels = [[tuple(l) for l in ls] for ls, _ in sel]
    p = np.array([q for _, q in sel])
    has = lambda pred: np.array([any(pred(l) for l in ls) for ls in labels])
    is_pp0 = lambda l: len(l) == 4 and isinstance(l[2], float)

    # rows: prograde overtones selected at any t0, then PP^(0) and PP^(1) ((3,2,0) is a candidate but not shown); bars
    # hatched where the mirror is also in
    rows, presence, mirror = [], [], []
    for n in range(N_MAX + 1):
        if n == 0 or has(lambda l, n=n: l == (2, 2, n, 1)).any():
            rows.append(f"$n = {n}$")
            presence.append(has(lambda l, n=n: l == (2, 2, n, 1)))
            mirror.append(has(lambda l, n=n: l == (2, 2, n, -1)))
    for name, pred in ((r"$\mathrm{PP}^{(0)}$", is_pp0), (r"$\mathrm{PP}^{(1)}$", lambda l: "GDW" in l)):
        if has(pred).any():
            rows.append(name)
            presence.append(has(pred))
            mirror.append(np.zeros(len(sel), bool))
    plot(T0S, rows, np.array(presence), np.array(mirror), p, f"figs/5_mode_content{TAG}.pdf")
    for name, pres in zip(rows, presence):
        print(f"{name:24s} selected at t0 = {', '.join(f'{t:g}' for t in T0S[pres][[0, -1]]) if pres.any() else '-'} "
              f"({pres.sum()} of {len(T0S)})")
