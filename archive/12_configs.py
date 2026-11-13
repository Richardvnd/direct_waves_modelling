"""Which configuration best showcases PP^(1)? (data kind) x (training window) x (noise model) x (simulation).

Configurations: the 10 non-precessing SXS Ext-CCE runs (the only runs with a pretrained noise model and a Lev4
resolution) x {strain, news} x constants trained on T = 15 or 100 M windows (paper QNMs, t0 = -15..0 M from the strain
peak, on the same kind of data; 0_calibration.py and 11_windows.py) x {GP, WN} noise. (3,2,0) is in every model: Fig. 3
and Fig. 5 add it to each fit, Fig. 4 has (3,2,0)+- among the candidates.

Stage 1 (default): Fig. 3 mismatch scores (noise-independent) and Fig. 5 |C220| stability scores for every configuration.
Stage 2 (--select sim:kind:T:noise ...): the Fig. 4 selection. Scores as 10_showcase.py.
Writes results/12_configs_*.{npz,json}; logs/12_configs.log.
"""

import os

# one thread per worker: 16 workers x default threading (BLAS, XLA) oversubscribed the 16 cores and filled memory and swap
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import json
import sys
from multiprocessing import Pool

import bayrnr
import numpy as np

from core import load_cce, pp0

HERE = os.path.dirname(os.path.abspath(__file__))


def module(name, path):
    argv, sys.argv = sys.argv, sys.argv[:1]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.argv = argv
    return m


sc = module("sc", "10_showcase.py")
_cals = json.load(open(os.path.join(HERE, "results", "11_windows_calibrations.json")))
CONSTS = {
    ("strain", 15): tuple(bayrnr.core.GDW),
    ("news", 15): tuple(np.load(os.path.join(HERE, "results", "news_calibration.npy"))),
    ("strain", 100): tuple(_cals["strain | paper (220, 221, mirrors, 320) | 100 | -15..0"]["consts"]),
    ("news", 100): tuple(_cals["paper (220, 221, mirrors, 320) | 100 | -15..0"]["consts"]),
}
SIMS = sc.SIMS
KINDS, TS, NOISES = ("strain", "news"), (15, 100), ("GP", "WN")
T = 100.0                                                   # fitting window, M_f (Fig. 3) / M (Figs. 4, 5)
MM_T0 = np.array([-20.0, -15.0, -10.0, -5.0, 0.0, 10.0, 20.0])
NS = range(0, 8)
AS_T0 = sc.AS_T0
MIX = (3, 2, 0, 1)
OUT1 = os.path.join(HERE, "results", "12_configs_stage1.npz")
JOBS = os.path.join(HERE, "results", "12_configs_jobs")   # one file per finished job, so an interrupted sweep resumes
WORKERS = 8
OUT2 = os.path.join(HERE, "results", "12_configs_select_{}.json")


def setup(sim, kind, Ttr):
    bayrnr.core.GDW = CONSTS[kind, Ttr]
    wf = load_cce(sim, kind)
    w0 = pp0(wf.chif) / wf.Mf
    return wf, (2, 2, w0.real, w0.imag), (2, 2, "GDW")


def mismatches(job):
    """Fig. 3: mismatch[family (QNM, PP0, PP1), N, t0] with (3,2,0) in every model, and the Lev5-Lev4 floor[t0]."""
    sim, kind, Ttr = job
    wf, PP0, PP1 = setup(sim, kind, Ttr)
    lo = load_cce(sim, kind, lev=4)
    t, h5 = wf.times, np.asarray(wf[(2, 2)])
    h4 = np.interp(t, lo.times, np.asarray(lo[(2, 2)]).real) + 1j * np.interp(t, lo.times, np.asarray(lo[(2, 2)]).imag)
    floor = np.array([bayrnr.mismatch(h5[w], h4[w]) for w in ((t >= t0) & (t < t0 + T * wf.Mf) for t0 in MM_T0 * wf.Mf)])
    mm = np.zeros((3, len(NS), len(MM_T0)))
    for i, extra in enumerate([[], [PP0], [PP1]]):
        for N in NS:
            modes = [(2, 2, n, 1) for n in range(N + 1)] + extra + [MIX]
            fits = bayrnr.fit(wf, modes, t0=MM_T0 * wf.Mf, T=T * wf.Mf, K=1.0, spherical_modes=[(2, 2)],
                              num_samples=0, lite=True, progress_bar=False)
            mm[i, N] = [bayrnr.mismatch(f.model, f.data) for f in fits]
    return mm, floor, wf.chif


def amplitudes(job):
    """Fig. 5: median |C hat_220| [model (222, PP0, PP1), t0] on (2,2,0) + (2,2,1) + (3,2,0) + extra."""
    sim, kind, Ttr, noise = job
    wf, PP0, PP1 = setup(sim, kind, Ttr)
    K = bayrnr.GPNoise.pretrained(sim, kind=kind, kernel=noise)
    out = []
    for extra in [(2, 2, 2, 1), PP0, PP1]:
        modes = [(2, 2, 0, 1), (2, 2, 1, 1), MIX, extra]
        fits = bayrnr.fit(wf, modes, t0=AS_T0, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
        content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
        out.append(content.amplitudes((2, 2, 0, 1), t_ref=0.0, quantiles=(0.5,))[0])
    return np.array(out)


def select(job):
    sim, kind, Ttr, noise, t0 = job
    bayrnr.core.GDW = CONSTS[kind, Ttr]
    sc.CONST[kind] = CONSTS[kind, Ttr]
    return sc.select((sim, kind, noise, t0))


def job_path(kind_, job):
    return os.path.join(JOBS, f"{kind_}_" + "_".join(map(str, job)) + ".npz")


def run_job(task):
    """Run one Fig. 3 ("mm") or Fig. 5 ("amp") job and save it at once."""
    kind_, job = task
    if kind_ == "mm":
        mm, floor, chi = mismatches(job)
        np.savez(job_path(kind_, job), mm=mm, floor=floor, chi=chi)
    else:
        np.savez(job_path(kind_, job), amp=amplitudes(job))
    return task


def mm_scores(mm, floor):
    """As 10_showcase.mm_scores on the MM_T0 grid (pre-peak t0 = -20, -15, -10, -5)."""
    L = np.log10(mm[:, :, :4])
    return dict(eq=np.mean(L[0, 1:] - L[2, :-1]), vs0=np.mean(L[1, :-1] - L[2, :-1]), best=np.mean(L[0, 7] - L[2, 7]),
                head=np.mean(L[2, 7] - np.log10(floor[:4])))


if __name__ == "__main__":
    if "--select" in sys.argv:
        for c in sys.argv[sys.argv.index("--select") + 1:]:
            sim, kind, Ttr, noise = c.split(":")
            path = OUT2.format(c.replace(":", "_"))
            if os.path.exists(path):
                sel = json.load(open(path))
            else:
                with Pool(WORKERS) as pool:
                    sel = pool.map(select, [(sim, kind, int(Ttr), noise, t) for t in sc.SEL_T0])
                with open(path, "w") as f:
                    json.dump(sel, f)
            s = sc.sel_scores(sel)
            print(f"{sim} {kind:6s} T{Ttr:>3s} {noise}: PP1 {s['pp1']:.2f} (to {s['pp1_to']:+.0f})  PP0 {s['pp0']:.2f} "
                  f"(to {s['pp0_to']:+.0f})  PP1 w/o PP0 {s['only1']:.2f}  PP1 first {s['first']:.2f}  "
                  f"late terms {s['late']:.0f}", flush=True)
        sys.exit()

    print("constants:", {f"{k}, T={t}": np.round(v, 5).tolist() for (k, t), v in CONSTS.items()})
    jobs1 = [(s, k, t) for s in SIMS for k in KINDS for t in TS]
    jobs2 = [(s, k, t, n) for s in SIMS for k in KINDS for t in TS for n in NOISES]
    if os.path.exists(OUT1):
        z = np.load(OUT1)
        MM, FLOOR, AMP = z["mm"], z["floor"], z["amp"]
    else:
        os.makedirs(JOBS, exist_ok=True)
        todo = [("mm", j) for j in jobs1] + [("amp", j) for j in jobs2]
        todo = [t for t in todo if not os.path.exists(job_path(*t))]
        print(f"{len(todo)} jobs to run on {WORKERS} workers", flush=True)
        with Pool(WORKERS, maxtasksperchild=1) as pool:
            for k, (kind_, job) in enumerate(pool.imap_unordered(run_job, todo), 1):
                print(f"[{k}/{len(todo)}] done {kind_} {job}", flush=True)
        r1 = [np.load(job_path("mm", j), allow_pickle=True) for j in jobs1]
        MM = np.array([r["mm"] for r in r1])
        FLOOR = np.array([r["floor"] for r in r1])
        AMP = np.array([np.load(job_path("amp", j))["amp"] for j in jobs2])
        np.savez(OUT1, mm=MM, floor=FLOOR, amp=AMP, jobs1=np.array(jobs1, dtype=object), jobs2=np.array(jobs2, dtype=object))
    mmi = {j: i for i, j in enumerate(jobs1)}
    print("\nlog10 ratios before the peak (t0 = -20..-5): eq = QNM(N+1)/PP1(N), vs0 = PP0(N)/PP1(N), head = PP1(N=7)/floor;"
          "\nFig. 5 (with (3,2,0)): earliest t0 within 2% / 5% of the plateau from then on, max |excursion| over [-10, 20]")
    print(f"{'sim':4s} {'kind':6s} {'T':>3s} {'noise':5s} | {'eq':>4s} {'vs0':>4s} {'head':>5s} | {'PP1 2%':>6s} {'5%':>4s} "
          f"{'exc':>5s} | {'PP0 exc':>7s} | {'222 exc':>7s}")
    for j, (s, k, t, n) in enumerate(jobs2):
        m = mm_scores(MM[mmi[s, k, t]], FLOOR[mmi[s, k, t]])
        a = sc.as_scores(AMP[j])
        print(f"{s} {k:6s} {t:3d} {n:5s} | {m['eq']:4.2f} {m['vs0']:4.2f} {m['head']:5.2f} | {a['PP1'][0]:+6.0f} "
              f"{a['PP1'][1]:+4.0f} {a['PP1'][2]:5.3f} | {a['PP0'][2]:7.3f} | {a['222'][2]:7.3f}")
