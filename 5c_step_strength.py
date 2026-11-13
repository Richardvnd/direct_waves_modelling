"""How decisively each candidate wins the first two steps of the greedy selection (5_mode_content.py: (2,2,0) always in the
model, so step 1 is the first term added to it), for t0 = -20..30 M. At each step the model so far is the path actually
selected (the |b|^2 winner of the previous steps); each eligible candidate c is added in turn and we record
    |b|^2   the selection statistic of bayrnr.select (mu^T Sigma^-1 mu of c's amplitude), and
    R       = chi^2(path + c) / chi^2(path), the fraction of the remaining (whitened, same noise model) residual that is
              left after adding c. For a linear model chi^2(path) - chi^2(path + c) = |b|^2, so chi^2 of the empty
              model (the data) is chi^2(c) + |b_c|^2.
Cached per start time in results/5c_step_strength{TAG}.json. Writes figs/5c_step_residual{TAG}.pdf (R, log scale; one
panel per step) and figs/5c_step_b2{TAG}.pdf (|b|^2, one panel per step)."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import json
import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from bayrnr.results import significance_from_gaussian

from plot_config import PlotConfig

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mode_ranking", os.path.join(HERE, "5b_mode_ranking.py"))
mr = importlib.util.module_from_spec(spec)
sys.modules["mode_ranking"] = mr
_argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(mr)
sys.argv = _argv
mc = mr.mc

T0S = np.arange(-20.0, 30.1, 1.0)
STEPS = 2
CACHE = os.path.join(HERE, "results", f"5c_step_strength{mc.TAG}.json")
SHOW = [("pp", 1), ("pp", 0), ("qnm", 1, 1), ("320", 1)]   # drawn in colour; the rest in light grey


def key(c):
    return mr.key(bayrnr.parse_mode(c).label)


def eligible(path):
    """Candidates allowed next (prograde_sequential: prograde (2,2,n) in order of n, everything else in any order)."""
    n_next = 1 + max([key(c)[1] for c in path if key(c)[:1] == ("qnm",) and key(c)[2] == 1], default=-1)
    return [c for c in mc.CANDIDATES if c not in path
            and not (key(c)[0] == "qnm" and key(c)[2] == 1 and key(c)[1] != n_next)]


def steps(t0):
    """[{key: (|b|^2, R)} for each step] along the selected path at one start time."""
    fit = lambda modes: bayrnr.fit(mc.wf, modes, t0=t0, T=mc.T, K=mc.K, spherical_modes=mc.SPH, num_samples=0,
                                   progress_bar=False)
    path, out = list(mc.INITIAL), []
    for _ in range(STEPS):
        trials = {}
        for c in eligible(path):
            f = fit(path + [c])
            p = 2 * len(path)
            b2 = significance_from_gaussian(f.mean[p:p + 2], f.covariance[p:p + 2, p:p + 2])[2]
            trials[c] = (float(b2), float(f.chi2_reference))
        chi2_path = fit(path).chi2_reference if path else next(iter(trials.values()))[1] + next(iter(trials.values()))[0]
        out.append({str(key(c)): (b2, chi2 / chi2_path) for c, (b2, chi2) in trials.items()})
        path.append(max(trials, key=lambda c: trials[c][0]))
    return out


if __name__ == "__main__":
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) and "--refit" not in sys.argv else {}
    todo = [t for t in T0S if f"{t:g}" not in cache]
    if todo:
        with Pool(8) as pool:
            cache.update({f"{t:g}": v for t, v in zip(todo, pool.map(steps, todo))})
        with open(CACHE, "w") as f:
            json.dump(cache, f)

    config = PlotConfig()
    config.apply_style()
    for what, ylabel, path, j in (("residual", r"$\chi^2_{\mathrm{path}+c} \,/\, \chi^2_{\mathrm{path}}$",
                                   f"figs/5c_step_residual{mc.TAG}.pdf", 1),
                                  ("b2", r"$|b|^2$", f"figs/5c_step_b2{mc.TAG}.pdf", 0)):
        fig, axes = plt.subplots(STEPS, 1, sharex=True, figsize=(config.fig_width_2, 1.5 * config.fig_height),
                                 gridspec_kw=dict(hspace=0.08))
        for s, ax in enumerate(axes):
            keys = sorted({k for t in T0S for k in cache[f"{t:g}"][s]})
            val = lambda k: np.array([cache[f"{t:g}"][s].get(k, (np.nan, np.nan))[j] for t in T0S])
            for k in keys:
                if eval(k) not in SHOW:
                    ax.plot(T0S, val(k), color="0.82", lw=0.6, zorder=1)
            for kk in SHOW:
                colour, alpha, ls, label = mr.style(kk)
                ax.plot(T0S, val(str(kk)), ls, color=colour, alpha=alpha, lw=1.4 if kk == ("pp", 1) else 1.0,
                        label=label, zorder=3 if kk[0] == "pp" else 2)
            ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            ax.text(0.01, 0.06, f"step {s + 1}", transform=ax.transAxes, fontsize=8)
        axes[0].plot([], [], color="0.82", lw=0.6, label="other candidates")
        axes[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.0)
        axes[-1].set_xlim(T0S[0], T0S[-1])
        axes[-1].set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

    for s in range(STEPS):
        print(f"step {s + 1}: winner (R) / runner-up (R)")
        for t in T0S:
            d = cache[f"{t:g}"][s]
            w, r = sorted(d, key=lambda k: -d[k][0])[:2]
            if t % 5 == 0:
                print(f"  t0 = {t:+3.0f}: {w:14s} {d[w][1]:.1e}   {r:14s} {d[r][1]:.1e}   "
                      + "  ".join(f"{k}: {d[str(k)][1]:.1e}" for k in SHOW if str(k) in d and str(k) not in (w, r)))
