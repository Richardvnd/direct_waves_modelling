"""Greedy selection of QNMs, DW (gamma = 0) and DW in the (2,2) mode against start time (as Fig. 1 of
arXiv:2510.13954). Top: the mode content; bottom: the first five terms in selection order. Selections are cached in
results/5_mode_content{TAG}.json (--refit to redo)."""

from core import KIND, NOISE, SIM, TAG, dw0, load_cce   # first: one thread per worker

import json
import os
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from bayrnr.content import PALETTE
from plot_config import PlotConfig

T0S = np.arange(-25.0, 60.1, 1.0)
T, THRESHOLD, N_MAX = 100.0, 0.9999, 6
LOOK_ELSEWHERE = False           # the best of k candidates must pass threshold**(1/k)
PRUNE = False                    # backward step: drop terms no longer significant in the selected model
SPH = [(2, 2)]
CACHE = f"results/5_mode_content{TAG}.json"

wf = load_cce(SIM, KIND)
K = bayrnr.GPNoise.pretrained(SIM, kind=KIND, kernel=NOISE)
config = PlotConfig()

w0 = dw0(wf.chif) / wf.Mf       # custom frequencies are in data units
INITIAL = [(2, 2, 0, 1)]          # the fundamental mode is always in the model
DW0, DW1 = (2, 2, w0.real, w0.imag), (2, 2, "GDW")
QNM_COLOUR = PALETTE[0]          # BayRNR's colour for the l = 2 group
CANDIDATES = ([(*lm, n, 1) for lm in SPH for n in range(1, N_MAX + 1)]
              + [(*lm, n, -1) for lm in SPH for n in range(N_MAX + 1)]
              + SPH + [DW0, DW1] + [(3, 2, 0, 1), (3, 2, 0, -1)])


def select(t0):
    """Selected terms (in order of selection) and the final p-value at one start time."""
    res = bayrnr.select(wf, CANDIDATES, t0, T, modes=INITIAL, K=K, spherical_modes=SPH, threshold=THRESHOLD,
                        candidate_type="prograde_sequential", n_max=N_MAX, prune=PRUNE,
                        look_elsewhere=LOOK_ELSEWHERE, progress_bar=False)
    print(f"t0 = {t0:g}: {[str(bayrnr.parse_mode(m)) for m in res.modes if m not in INITIAL]}", flush=True)
    return [bayrnr.parse_mode(m).label for m in res.modes], float(bayrnr.ModeContent([res]).p_values[0])


def selections(t0s, cache=CACHE):
    """select() at each start time, cached per t0 in `cache` (only missing start times are fitted)."""
    sel = json.load(open(cache)) if os.path.exists(cache) and "--refit" not in sys.argv else {}
    todo = [t for t in t0s if f"{t:g}" not in sel]
    if todo:
        with Pool(8) as pool:
            sel.update({f"{t:g}": v for t, v in zip(todo, pool.map(select, todo))})
        with open(cache, "w") as f:
            json.dump(sel, f)
    return [sel[f"{t:g}"] for t in t0s]


def majority(x):
    """3-point majority filter along t0: fills one-sample gaps and drops one-sample blips (terms at the threshold)."""
    x = np.asarray(x, bool)
    pad = np.concatenate([x[..., :1], x, x[..., -1:]], axis=-1).astype(int)
    return pad[..., :-2] + pad[..., 1:-1] + pad[..., 2:] >= 2


def plot(ax, t0, rows, presence, mirror, p_values):
    """Mode content on `ax`: one row per term, bars where selected (hatched where the mirror is also selected), grey
    where the final fit's p-value exceeds 0.9."""
    dt = np.median(np.diff(t0)) if len(t0) > 1 else 1.0
    presence, mirror = majority(presence), majority(mirror)
    for y, (label, present, hatched) in enumerate(zip(rows, presence, mirror)):
        n = int(label.strip("$").split("=")[1]) if label.startswith("$n =") else None
        colour, alpha = ((QNM_COLOUR, max(1 - 0.12 * n, 0.1)) if n is not None else
                         (config.color_lr, 1.0) if "gamma = 0" in label else (config.color_dw, 1.0))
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


def content_rows(sel):
    """(rows, presence, mirror, p): prograde overtones selected at any t0, then DW (gamma = 0) and DW; (3,2,0) is not
    shown. `mirror` marks where the mirror overtone is also selected."""
    labels = [[tuple(l) for l in ls] for ls, _ in sel]
    p = np.array([q for _, q in sel])
    has = lambda pred: np.array([any(pred(l) for l in ls) for ls in labels])
    is_dw0 = lambda l: len(l) == 4 and isinstance(l[2], float)
    rows, presence, mirror = [], [], []
    for n in range(N_MAX + 1):
        if n == 0 or has(lambda l, n=n: l == (2, 2, n, 1)).any():
            rows.append(f"$n = {n}$")
            presence.append(has(lambda l, n=n: l == (2, 2, n, 1)))
            mirror.append(has(lambda l, n=n: l == (2, 2, n, -1)))
    for name, pred in ((r"$\mathrm{DW}\,(\gamma = 0)$", is_dw0), (r"$\mathrm{DW}$", lambda l: "GDW" in l)):
        if has(pred).any():
            rows.append(name)
            presence.append(has(pred))
            mirror.append(np.zeros(len(sel), bool))
    return rows, np.array(presence), np.array(mirror), p


def key(label):
    """Tile key of a selected term: ('qnm', n, p), ('dw', 0 or 1), ('320', p) or ('const',)."""
    label = tuple(label)
    if "GDW" in map(str, label):
        return ("dw", 1)
    if len(label) == 2:
        return ("const",)
    if isinstance(label[2], float):
        return ("dw", 0)
    l, m, n, p = label
    return ("320", p) if l == 3 else ("qnm", n, p)


def style(k):
    """(colour, alpha, hatched, legend label) of a tile key."""
    if k[0] == "qnm":
        _, n, p = k
        return QNM_COLOUR, max(1 - 0.12 * n, 0.15), p == -1, rf"$(2,2,{n})$" if p == 1 else None
    if k[0] == "dw":
        return ((config.color_dw, 1.0, False, r"$\mathrm{DW}$") if k[1] == 1 else
                (config.color_lr, 1.0, False, r"$\mathrm{DW}\,(\gamma = 0)$"))
    if k[0] == "320":
        return config.colormap2(0.25), 1.0, k[1] == -1, r"$(3,2,0)$" if k[1] == 1 else None
    return "0.5", 1.0, False, "constant"


def plot_order(ax, sel, n_max=5):
    """The first `n_max` terms of each greedy selection as a tile map, row r the r-th term selected."""
    grid = [[key(l) for l in labels[:n_max]] + [None] * (n_max - len(labels[:n_max])) for labels, _ in sel]
    for r in range(n_max):   # one rectangle per run of identical tiles, avoiding anti-aliasing seams
        i = 0
        while i < len(T0S):
            k, j = grid[i][r], i
            while j < len(T0S) and grid[j][r] == k:
                j += 1
            if k is not None:
                colour, alpha, hatched, _ = style(k)
                ax.add_patch(plt.Rectangle((T0S[i] - 0.5, r + 0.5), j - i, 1.0, facecolor=colour, alpha=alpha,
                                           edgecolor="none", hatch="//////" if hatched else None))
            i = j
    ax.set_ylim(n_max + 0.5, 0.5)
    ax.set_yticks(range(1, n_max + 1))
    ax.tick_params(axis="y", direction="out", right=False, length=2)
    ax.set_xlim(T0S[0] - 0.5, T0S[-1] + 0.5)
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel("Selection order")
    used = sorted({k for col in grid for k in col if k is not None}, key=lambda k: (k[0] != "qnm", k[0], k[1:]))
    patches = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=a, edgecolor="none", label=lab)
               for c, a, _, lab in map(style, used) if lab is not None]
    patches.append(plt.Rectangle((0, 0), 1, 1, facecolor="0.75", edgecolor="0.2", linewidth=0, hatch="//////",
                                 label="retrograde"))
    ax.legend(handles=patches, frameon=False, fontsize=7, loc="lower right", ncol=2, handlelength=1.4,
              columnspacing=1.0, borderaxespad=0.3)


if __name__ == "__main__":
    sel = selections(T0S)
    rows, presence, mirror, p = content_rows(sel)
    config.apply_style()
    fig, (top, ax) = plt.subplots(2, 1, sharex=True, figsize=(config.fig_width_2, 1.48 * config.fig_height),
                                  gridspec_kw=dict(height_ratios=(1.0, 1.0), hspace=0.08))
    plot(top, T0S, rows, presence, mirror, p)
    top.set_xlabel("")
    plot_order(ax, sel)
    fig.savefig(f"figs/5_mode_content_ranking{TAG}.pdf", bbox_inches="tight")
    for name, pres in zip(rows, presence):
        print(f"{name:24s} selected at t0 = {', '.join(f'{t:g}' for t in T0S[pres][[0, -1]]) if pres.any() else '-'} "
              f"({pres.sum()} of {len(T0S)})")
