"""Variation of Fig. 5: the position of each term in the greedy selection order (1 = (2,2,0), always in the model; 2 = the first term added,
...; the first 5 shown) against start time, as continuous lines (dropping out of the bottom of the axes where a term is not selected), for t0 = -20..30 M. Same data, noise
model, candidates and colours as 5_mode_content.py (overtones by n in BayRNR's l = 2 colour, mirrors dotted, (3,2,0) in
red from the secondary palette, PP^(1) solid and PP^(0) dashed in the special colour). Selections cached per start time in
results/5b_mode_ranking{TAG}.json (--refit to redo). Writes figs/5b_mode_ranking{TAG}.pdf and, as a tile map (one row per
selection step), figs/5b_mode_ranking_tiles{TAG}.pdf."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import json
import sys
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mode_content", os.path.join(HERE, "5_mode_content.py"))
mc = importlib.util.module_from_spec(spec)
sys.modules["mode_content"] = mc            # so that the worker processes can unpickle its functions
_argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(mc)
sys.argv = _argv

T0S = np.arange(-20.0, 30.1, 1.0)
CACHE = os.path.join(HERE, "results", f"5b_mode_ranking{mc.TAG}.json")
COLOUR_320 = PlotConfig().colormap2(0.65)   # red, from the secondary (magma) palette


def key(label):
    """Plot key of a selected term: ('qnm', n, p), ('pp', 0 or 1), ('320', p) or ('const',)."""
    label = tuple(label)
    if "GDW" in map(str, label):
        return ("pp", 1)
    if len(label) == 2:
        return ("const",)
    if isinstance(label[2], float):
        return ("pp", 0)
    l, m, n, p = label
    return ("320", p) if l == 3 else ("qnm", n, p)


def style(k):
    """(colour, alpha, linestyle, legend label) of a plot key."""
    if k[0] == "qnm":
        _, n, p = k
        return (mc.QNM_COLOUR, max(1 - 0.12 * n, 0.15), "-" if p == 1 else ":",
                rf"$(2,2,{n})$" if p == 1 else None)
    if k[0] == "pp":
        return mc.SPECIAL_COLOUR, 1.0, "-" if k[1] == 1 else "--", rf"$\mathrm{{PP}}^{{({k[1]})}}$"
    if k[0] == "320":
        return COLOUR_320, 1.0, "-" if k[1] == 1 else ":", r"$(3,2,0)$" if k[1] == 1 else None
    return "0.5", 1.0, "-", "constant"


if __name__ == "__main__":
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) and "--refit" not in sys.argv else {}
    if isinstance(cache, list):   # older format: a list over t0 = -20..20
        cache = {f"{t:g}": v for t, v in zip(np.arange(-20.0, 20.1, 1.0), cache)}
    todo = [t for t in T0S if f"{t:g}" not in cache]
    if todo:
        with Pool(8) as pool:
            cache.update({f"{t:g}": v for t, v in zip(todo, pool.map(mc.select, todo))})
        with open(CACHE, "w") as f:
            json.dump(cache, f)
    sel = [cache[f"{t:g}"] for t in T0S]
    OFF = 7.0    # rank given to a term that is not selected: just below the axes, so its line slopes out instead of breaking
    ranks = {}   # key -> rank at each t0
    for i, (labels, _) in enumerate(sel):
        for r, lab in enumerate(labels, start=1):
            ranks.setdefault(key(lab), np.full(len(T0S), OFF))[i] = r

    config = PlotConfig()
    config.apply_style()
    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    order = sorted(ranks, key=lambda k: (k[0] != "qnm", k[0], k[1:]))
    order_shown = [k for k in order if np.min(ranks[k]) <= 5]
    for k in order_shown:
        colour, alpha, ls, label = style(k)
        lw = 1.4 if k == ("pp", 1) else 1.0
        ax.plot(T0S, ranks[k], ls, color=colour, alpha=alpha, lw=lw, label=label,
                zorder=3 if k[0] == "pp" else 2)
    n_max = 5    # the first five selected terms
    ax.set_ylim(n_max + 0.5, 0.5)
    ax.set_yticks(range(1, n_max + 1))
    ax.set_xlim(T0S[0], T0S[-1])
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel("Selection order")
    handles, labels = ax.get_legend_handles_labels()
    blank = plt.Line2D([], [], ls="none")
    handles += [blank, plt.Line2D([], [], color="k", ls="-", lw=1.0), plt.Line2D([], [], color="k", ls=":", lw=1.0)]
    labels += ["", "prograde", "mirror"]
    ax.legend(handles, labels, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.0)
    fig.savefig(f"figs/5b_mode_ranking{mc.TAG}.pdf", bbox_inches="tight")
    # the same information as a tile map: one row per selection step, each tile coloured by the term added at that step
    fig, ax = plt.subplots(figsize=(config.fig_width_2, 0.75 * config.fig_height))
    used = set()
    for i, (labels, _) in enumerate(sel):
        for r, lab in enumerate(labels[:n_max], start=1):
            k = key(lab)
            used.add(k)
            colour, alpha, ls, _ = style(k)
            ax.add_patch(plt.Rectangle((T0S[i] - 0.5, r - 0.5), 1.0, 1.0, facecolor=colour, alpha=alpha if ls != "--" else 0.5,
                                       edgecolor="none", hatch="//////" if ls == ":" else ("...." if ls == "--" else None)))
    ax.set_ylim(n_max + 0.5, 0.5)
    ax.set_yticks(range(1, n_max + 1))
    ax.set_xlim(T0S[0] - 0.5, T0S[-1] + 0.5)
    ax.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
    ax.set_ylabel("Selection step")
    patches = []
    for k in [k for k in order if k in used]:
        colour, alpha, ls, label = style(k)
        if label is None:   # mirrors: one entry per colour in the hatched key below
            continue
        patches.append(plt.Rectangle((0, 0), 1, 1, facecolor=colour, alpha=alpha if ls != "--" else 0.5, edgecolor="none",
                                     hatch="...." if ls == "--" else None, label=label))
    patches.append(plt.Rectangle((0, 0), 1, 1, facecolor="0.75", edgecolor="0.2", linewidth=0, hatch="//////", label="mirror"))
    ax.legend(handles=patches, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=1.4)
    fig.savefig(f"figs/5b_mode_ranking_tiles{mc.TAG}.pdf", bbox_inches="tight")

    for k in order:
        r = ranks[k]
        print(f"{str(k):16s} selected at {np.sum(r != OFF):2d} of {len(T0S)} start times; ranks "
              + " ".join("." if x == OFF else f"{x:.0f}" for x in r))
