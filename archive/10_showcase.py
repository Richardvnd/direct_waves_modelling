"""Which (simulation, data kind, noise model) best showcases PP^(1) in Figs. 3-5?

Candidates: the 10 non-precessing SXS Ext-CCE runs (the only runs with a pretrained noise model and a Lev4 resolution
for the numerical-error band), the (2,2) strain or news with the matching calibration (bayrnr.core.GDW on strain,
results/news_calibration.npy on news; both 0_calibration.py windows), and the pretrained GP or white (WN) noise.

Stage 1 (default): Fig. 3 mismatches (noise-independent) and Fig. 5 (2,2,0) amplitudes for every configuration.
Stage 2 (--select sim:kind:noise ...): the Fig. 4 mode-content selection with (3,2,0)+- among the candidates.
Writes results/10_showcase_*.npz and prints the score tables (logs/10_showcase.log).
"""

import json
import os
import sys
from multiprocessing import Pool

import bayrnr
import numpy as np

from core import load_cce, pp0

HERE = os.path.dirname(os.path.abspath(__file__))
SIMS = ["0001", "0002", "0003", "0004", "0005", "0006", "0007", "0010", "0011", "0012"]
Q = {"0010": 4, "0011": 4, "0012": 4}   # the others are q = 1 (direct_waves_LR/simulations.py)
KINDS, NOISES = ("strain", "news"), ("GP", "WN")
CONST = {"strain": tuple(bayrnr.core.GDW), "news": tuple(np.load(os.path.join(HERE, "results", "news_calibration.npy")))}
T = 100.0
MM_T0 = np.arange(-30.0, 30.1, 1.0)          # Fig. 3 grid, M_f
NS = range(0, 8)
AS_T0 = np.arange(-20.0, 60.1, 1.0)          # Fig. 5 grid, M (data units, as 5_amplitude_stability.py)
SEL_T0 = np.arange(-20.0, 60.1, 1.0)         # Fig. 4 grid
OUT1 = os.path.join(HERE, "results", "10_showcase_stage1.npz")
OUT2 = os.path.join(HERE, "results", "10_showcase_select_{}.json")


def setup(sim, kind):
    bayrnr.core.GDW = CONST[kind]
    wf = load_cce(sim, kind)
    w0 = pp0(wf.chif) / wf.Mf
    return wf, (2, 2, w0.real, w0.imag), (2, 2, "GDW")


def mismatches(job):
    """Fig. 3 for (sim, kind): mismatch[family, N, t0] (families QNM, PP0, PP1) and the Lev5-Lev4 floor[t0]."""
    sim, kind = job
    wf, PP0, PP1 = setup(sim, kind)
    lo = load_cce(sim, kind, lev=4)
    t, h5 = wf.times, np.asarray(wf[(2, 2)])
    h4 = np.interp(t, lo.times, np.asarray(lo[(2, 2)]).real) + 1j * np.interp(t, lo.times, np.asarray(lo[(2, 2)]).imag)
    floor = np.array([bayrnr.mismatch(h5[w], h4[w]) for w in ((t >= t0) & (t < t0 + T * wf.Mf) for t0 in MM_T0 * wf.Mf)])
    mm = np.zeros((3, len(NS), len(MM_T0)))
    for i, extra in enumerate([[], [PP0], [PP1]]):
        for N in NS:
            modes = [(2, 2, n, 1) for n in range(N + 1)] + extra
            fits = bayrnr.fit(wf, modes, t0=MM_T0 * wf.Mf, T=T * wf.Mf, K=1.0, spherical_modes=[(2, 2)],
                              num_samples=0, lite=True, progress_bar=False)
            mm[i, N] = [bayrnr.mismatch(f.model, f.data) for f in fits]
    return mm, floor, wf.chif


def amplitudes(job):
    """Fig. 5 for (sim, kind, noise): median |C hat_220| [model, t0] for + (2,2,2), + PP0, + PP1."""
    sim, kind, noise = job
    wf, PP0, PP1 = setup(sim, kind)
    K = bayrnr.GPNoise.pretrained(sim, kind=kind, kernel=noise)
    base = [(2, 2, 0, 1), (2, 2, 1, 1)]
    out = []
    for extra in [(2, 2, 2, 1), PP0, PP1]:
        modes = base + [extra]
        fits = bayrnr.fit(wf, modes, t0=AS_T0, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
        content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
        out.append(content.amplitudes((2, 2, 0, 1), t_ref=0.0, quantiles=(0.5,))[0])
    return np.array(out)


def select(job):
    """Fig. 4 selection at one t0 for (sim, kind, noise), with (3,2,0)+- as candidates."""
    sim, kind, noise, t0 = job
    wf, PP0, PP1 = setup(sim, kind)
    K = bayrnr.GPNoise.pretrained(sim, kind=kind, kernel=noise)
    cands = ([(2, 2, n, 1) for n in range(1, 7)] + [(2, 2, n, -1) for n in range(7)] + [(2, 2), PP0, PP1]
             + [(3, 2, 0, 1), (3, 2, 0, -1)])
    res = bayrnr.select(wf, cands, t0, T, modes=[(2, 2, 0, 1)], K=K, spherical_modes=[(2, 2)], threshold=0.9999,
                        candidate_type="prograde_sequential", n_max=6, progress_bar=False)
    # the full result holds every fit (~10 MB per t0): keep the selected labels, in order, and the final p-value
    return [bayrnr.parse_mode(m).label for m in res.modes], float(bayrnr.ModeContent([res]).p_values[0])


# ---------------------------------------------------------------- scores

def mm_scores(mm, floor):
    """Pre-peak (t0 = -20, -15, -10, -5) mismatch scores, all log10, averaged over t0 (and N = 0..6 where stated):
    eq   : QNM-only with N+1 overtones over PP^(1) with N (same parameter count), mean over N
    vs0  : PP^(0) over PP^(1) at the same N, mean over N
    best : QNM-only over PP^(1) at N = 7
    head : PP^(1) at N = 7 over the Lev5-Lev4 floor (how far the best PP^(1) fit is above numerical error)."""
    idx = [int(np.argmin(np.abs(MM_T0 - t))) for t in (-20, -15, -10, -5)]
    L = np.log10(mm[:, :, idx])
    return dict(eq=np.mean(L[0, 1:] - L[2, :-1]), vs0=np.mean(L[1, :-1] - L[2, :-1]), best=np.mean(L[0, 7] - L[2, 7]),
                head=np.mean(L[2, 7] - np.log10(floor[idx])))


def stable_from(rel, tol):
    """Earliest t0 from which |rel| <= tol for all later t0."""
    bad = np.flatnonzero(~(np.abs(rel) <= tol))
    return AS_T0[bad[-1] + 1] if bad.size and bad[-1] + 1 < len(AS_T0) else (AS_T0[0] if not bad.size else np.nan)


def as_scores(A):
    """Per model: the earliest t0 with the median within 2% and 5% of the plateau (median over t0 in [20, 60]) from
    then on, and the largest relative excursion over t0 in [-10, 20]."""
    out = {}
    for name, a in zip(("222", "PP0", "PP1"), A):
        rel = a / np.median(a[(AS_T0 >= 20) & (AS_T0 <= 60)]) - 1
        w = (AS_T0 >= -10) & (AS_T0 <= 20)
        out[name] = (stable_from(rel, 0.02), stable_from(rel, 0.05), np.max(np.abs(rel[w])))
    return out


def sel_scores(sel):
    """sel: [(labels, p)] over SEL_T0. Fractions of t0 in [-20, 20] with PP1 / PP0 selected, fraction where PP1 is selected without PP0, how often
    PP1 enters before PP0 when both are selected, and the median number of terms at t0 >= 30."""
    t0 = SEL_T0
    labels = [ls for ls, _ in sel]
    is_pp1 = lambda l: "GDW" in l                                  # labels are (2, 2, "GDW")
    is_pp0 = lambda l: len(l) == 4 and isinstance(l[2], float)     # and (2, 2, Re w, Im w)
    w = (t0 >= -20) & (t0 <= 20)
    p1 = np.array([any(map(is_pp1, ls)) for ls in labels])
    p0 = np.array([any(map(is_pp0, ls)) for ls in labels])
    first = [next(i for i, l in enumerate(ls) if is_pp1(l)) < next(i for i, l in enumerate(ls) if is_pp0(l))
             for ls, a, b in zip(labels, p1, p0) if a and b]
    late = [len(ls) for ls, t in zip(labels, t0) if t >= 30]
    return dict(pp1=p1[w].mean(), pp0=p0[w].mean(), only1=(p1 & ~p0)[w].mean(),
                first=np.mean(first) if first else np.nan, late=np.median(late) if late else np.nan,
                pp1_to=t0[p1].max() if p1.any() else np.nan, pp0_to=t0[p0].max() if p0.any() else np.nan)


def main():
    if "--plot-json" in sys.argv:   # --plot-json src.json out.pdf: Fig. 4 from any saved selection on SEL_T0
        src, out = sys.argv[sys.argv.index("--plot-json") + 1:][:2]
        plot_select(None, None, None, out, src)
        return
    if "--plot" in sys.argv:   # --plot sim:kind:noise ...: Fig. 4 from saved selections -> figs/10_showcase_select_*.pdf
        for c in sys.argv[sys.argv.index("--plot") + 1:]:
            plot_select(*c.split(":"), f"figs/10_showcase_select_{c.replace(':', '_')}.pdf")
        return
    if "--select" in sys.argv:
        configs = [a.split(":") for a in sys.argv[sys.argv.index("--select") + 1:]]
        for sim, kind, noise in configs:
            path = OUT2.format(f"{sim}_{kind}_{noise}")
            if os.path.exists(path):
                with open(path) as f:
                    sel = json.load(f)
            else:
                with Pool(16) as pool:
                    sel = pool.map(select, [(sim, kind, noise, t) for t in SEL_T0])
                with open(path, "w") as f:
                    json.dump(sel, f)
            s = sel_scores(sel)
            print(f"{sim} {kind:6s} {noise}: PP1 {s['pp1']:.2f} (to {s['pp1_to']:+.0f})  PP0 {s['pp0']:.2f} "
                  f"(to {s['pp0_to']:+.0f})  PP1 w/o PP0 {s['only1']:.2f}  PP1 first {s['first']:.2f}  "
                  f"late terms {s['late']:.0f}", flush=True)
        return

    if os.path.exists(OUT1):
        z = np.load(OUT1)
        MM, FLOOR, CHI, AMP = z["mm"], z["floor"], z["chi"], z["amp"]
    else:
        jobs1 = [(s, k) for s in SIMS for k in KINDS]
        jobs2 = [(s, k, n) for s in SIMS for k in KINDS for n in NOISES]
        with Pool(16) as pool:
            r1 = pool.map(mismatches, jobs1, chunksize=1)
            r2 = pool.map(amplitudes, jobs2, chunksize=1)
        MM = np.array([r[0] for r in r1]).reshape(len(SIMS), len(KINDS), 3, len(NS), len(MM_T0))
        FLOOR = np.array([r[1] for r in r1]).reshape(len(SIMS), len(KINDS), len(MM_T0))
        CHI = np.array([r[2] for r in r1]).reshape(len(SIMS), len(KINDS))[:, 0]
        AMP = np.array(r2).reshape(len(SIMS), len(KINDS), len(NOISES), 3, len(AS_T0))
        np.savez(OUT1, mm=MM, floor=FLOOR, chi=CHI, amp=AMP, sims=SIMS)

    print("Fig. 3 (pre-peak, log10 ratios; higher = bigger PP^(1) benefit; head = PP^(1) N=7 above NR floor)")
    print(f"{'sim':4s} {'q':>2s} {'chi':>5s} {'kind':6s} | {'eq':>5s} {'vs0':>5s} {'best':>5s} {'head':>5s}")
    for i, s in enumerate(SIMS):
        for j, k in enumerate(KINDS):
            m = mm_scores(MM[i, j], FLOOR[i, j])
            print(f"{s} {Q.get(s, 1):2d} {CHI[i]:5.3f} {k:6s} | {m['eq']:5.2f} {m['vs0']:5.2f} {m['best']:5.2f} {m['head']:5.2f}")
    print("\nFig. 5 (|C220| median vs plateau): earliest t0 within 2% / 5% from then on; max |excursion| over [-10, 20]")
    print(f"{'sim':4s} {'kind':6s} {'noise':5s} | {'PP1 2%':>6s} {'5%':>4s} {'exc':>5s} | {'PP0 2%':>6s} {'5%':>4s} "
          f"{'exc':>5s} | {'222 2%':>6s} {'5%':>4s} {'exc':>5s}")
    for i, s in enumerate(SIMS):
        for j, k in enumerate(KINDS):
            for l, n in enumerate(NOISES):
                a = as_scores(AMP[i, j, l])
                print(f"{s} {k:6s} {n:5s} | " + " | ".join(f"{a[m][0]:+6.0f} {a[m][1]:+4.0f} {a[m][2]:5.2f}"
                                                           for m in ("PP1", "PP0", "222")))


def plot_select(sim, kind, noise, path, src=None):
    """Fig. 4 from the saved selection (results/10_showcase_select_*.json), with 4_mode_content.plot."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "4_mode_content.py"))
    mc = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, sys.argv[:1]      # 4_mode_content reads its options from sys.argv on import
    spec.loader.exec_module(mc)
    sys.argv = argv
    with open(src or OUT2.format(f"{sim}_{kind}_{noise}")) as f:
        sel = json.load(f)
    labels = [[tuple(l) for l in ls] for ls, _ in sel]
    p = np.array([q for _, q in sel])
    has = lambda pred: np.array([any(pred(l) for l in ls) for ls in labels])
    qnms = [n for n in range(7) if n == 0 or has(lambda l, n=n: l == (2, 2, n, 1)).any()]
    rows, presence, mirror = [], [], []
    for n in qnms:
        rows.append(f"$n = {n}$"); presence.append(has(lambda l, n=n: l == (2, 2, n, 1)))
        mirror.append(has(lambda l, n=n: l == (2, 2, n, -1)))
    if has(lambda l: l == (3, 2, 0, 1)).any():
        rows.append("$(3,2,0)$"); presence.append(has(lambda l: l == (3, 2, 0, 1))); mirror.append(has(lambda l: l == (3, 2, 0, -1)))
    for name, pred in ((r"$\mathrm{PP}^{(0)}$", lambda l: len(l) == 4 and isinstance(l[2], float)),
                       (r"$\mathrm{PP}^{(1)}$", lambda l: "GDW" in l)):
        if has(pred).any():
            rows.append(name); presence.append(has(pred)); mirror.append(np.zeros(len(sel), bool))
    mc.plot(SEL_T0, rows, np.array(presence), np.array(mirror), p, path)




if __name__ == "__main__":
    main()
