"""Does the window length or the QNM set used in training, or the window length used in fitting, change the PP^(1) results?

(a) Training: the 0_calibration.py fit (mean log residual fraction over windows starting at t0 from the strain peak) on
    the (2,2) news of the 114 runs, varying the QNMs fitted alongside the PP, the window length T_train and the start
    times (-15..0 as in the paper, or -20..0 for comparison). Each calibration is scored on CCE:0010 news with the Fig. 3
    (mismatch, T_fit = 100) and Fig. 5 (|C220| stability, WN and GP noise) metrics of 10_showcase.py.
(b) Fitting: the paper's news constants, with the Fig. 3, 4 and 5 fits on windows of T_fit = 15, 30, 50, 100 M.

Writes results/11_windows_*.{npz,json}; the tables go to logs/11_windows.log.
"""

import importlib.util
import json
import os
import sys
from multiprocessing import Pool

import bayrnr
import numpy as np
from scipy.optimize import minimize

from core import load_cce

HERE = os.path.dirname(os.path.abspath(__file__))


def module(name, path):
    argv, sys.argv = sys.argv, sys.argv[:1]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.argv = argv
    return m


cal = module("cal", "0_calibration.py")
sc = module("sc", "10_showcase.py")

SIM = "0010"
DATA = os.path.join(HERE, "results", "11_windows_data.npz")
DATA_STRAIN = os.path.join(HERE, "results", "11_windows_data_strain.npz")
S_RANGE = (-25.0, 120.0)
CAL_OUT = os.path.join(HERE, "results", "11_windows_calibrations.json")
SCORE_OUT = os.path.join(HERE, "results", "11_windows_scores.npz")
FIT_OUT = os.path.join(HERE, "results", "11_windows_fit_{}.json")

Q = lambda l, n, p=1: (l, 2, n, p)
MODESETS = {
    "220+221": [Q(2, 0), Q(2, 1)],
    "paper (220, 221, mirrors, 320)": cal.QNMS,
    "paper + 222": cal.QNMS + [Q(2, 2)],
    "n<=3, mirrors n<=1, 320": [Q(2, n) for n in range(4)] + [Q(2, 0, -1), Q(2, 1, -1), Q(3, 0)],
}
T_TRAIN = (15.0, 30.0, 50.0, 100.0)
T0_SETS = {"-15..0": (-15.0, -10.0, -5.0, 0.0), "-20..0": (-20.0, -15.0, -10.0, -5.0, 0.0)}
T_FIT = (15.0, 30.0, 50.0, 100.0)
PAPER_NEWS = tuple(np.load(os.path.join(HERE, "results", "news_calibration.npy")))


# ---------------------------------------------------------------- training

def load(run):
    """(s, news, chi): s from the (2,2) strain peak in M_f, cut to S_RANGE (as 7c_news.py, wider)."""
    wf = {k: load_cce(run.split(":")[-1], k) if "ExtCCE" in run else bayrnr.load_sxs(run, kind=k, download=False)
          for k in ("strain", "news")}
    s = wf["strain"].times / wf["strain"].Mf
    h = np.asarray(wf["strain"][(2, 2)])
    sn = wf["news"].times / wf["news"].Mf
    n = np.asarray(wf["news"][(2, 2)])
    near = np.abs(s) < 60
    t_h = sc_peak(s[near], h[near])
    keep = (sn - t_h >= S_RANGE[0]) & (sn - t_h < S_RANGE[1])
    return sn[keep] - t_h, n[keep], wf["strain"].chif


def load_strain(run):
    """(s, strain, chi): s from the (2,2) strain peak in M_f, cut to S_RANGE."""
    wf = load_cce(run.split(":")[-1], "strain") if "ExtCCE" in run else bayrnr.load_sxs(run, kind="strain", download=False)
    s, h = wf.times / wf.Mf, np.asarray(wf[(2, 2)])
    near = np.abs(s) < 60
    s = s - sc_peak(s[near], h[near])
    keep = (s >= S_RANGE[0]) & (s < S_RANGE[1])
    return s[keep], h[keep], wf.chif


def sc_peak(t, y):
    i = int(np.argmax(np.abs(y)))
    a = np.abs(y[i - 1:i + 2])
    return t[i] + 0.5 * (a[0] - a[2]) / (a[0] - 2 * a[1] + a[2]) * (t[1] - t[0])


def residual_fraction(s, y, chif, s0, T, qnms, gdw):
    """0_calibration.residual_fraction with the window length and QNM set as arguments."""
    w = (s >= s0) & (s < s0 + T)
    s, y = s[w], y[w]
    X = np.exp(-1j * np.outer(s - s0, [bayrnr.kerr.omega(*q, chif) for q in qnms]))
    if gdw is not None:
        a, b, g = gdw
        ref = bayrnr.kerr.omega_light_ring(2, chif)
        X = np.column_stack([X, np.exp(-1j * (a * ref.real + 1j * b * ref.imag) * (s - s0) - 0.5 * g * (s**2 - s0**2))])
    amps = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.sum(np.abs(y - X @ amps) ** 2) / np.sum(np.abs(y) ** 2)


def cost(gdw, data, t0s, T, qnms):
    return np.mean([np.log(residual_fraction(s, y, c, s0, T, qnms, gdw)) for s, y, c in data for s0 in t0s])


def calibrate(job):
    key, data = job
    ms, T, t0k = key.split(" | ")
    args = (data, T0_SETS[t0k], float(T), MODESETS[ms])
    res = minimize(cost, cal.START, args=args, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
    return key, [float(v) for v in res.x], float(np.exp(res.fun)), float(np.exp(cost(None, *args)))


def calibrate_on(job):
    """(alpha, beta, gamma) and residual fraction on the given runs and start times (mode set, T from the label)."""
    label, data, t0s = job
    ms, T = label.split(" | ")[:2]
    args = (data, t0s, float(T), MODESETS[ms])
    res = minimize(cost, cal.START, args=args, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
    return [float(v) for v in res.x], float(np.exp(res.fun))


_W = {}


def _init(data, t0s, T, qnms):
    _W.update(data=data, t0s=t0s, T=T, qnms=qnms)


def _run_cost(args):
    i, gdw = args
    s, y, c = _W["data"][i]
    return [np.log(residual_fraction(s, y, c, s0, _W["T"], _W["qnms"], gdw)) for s0 in _W["t0s"]]


def calibrate_parallel(data, t0s, T, qnms, start, processes=16):
    """One global calibration with each cost evaluation spread over the runs (for long windows)."""
    with Pool(processes, initializer=_init, initargs=(data, t0s, T, qnms)) as pool:
        f = lambda x: float(np.mean(pool.map(_run_cost, [(i, tuple(x)) for i in range(len(data))])))
        res = minimize(f, start, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
        c0 = float(np.mean(pool.map(_run_cost, [(i, None) for i in range(len(data))])))
    return [float(v) for v in res.x], float(np.exp(res.fun)), float(np.exp(c0)), int(res.nfev)


# ---------------------------------------------------------------- scoring on CCE:0010 news

def setup(consts):
    bayrnr.core.GDW = tuple(consts)
    sc.CONST["news"] = tuple(consts)
    return sc.setup(SIM, "news")


def mm_job(job):
    """Fig. 3 mismatches (sc.mismatches with the window T_fit)."""
    consts, T = job
    setup(consts)
    sc.T = T
    return sc.mismatches((SIM, "news"))[:2]


def as_job(job):
    consts, noise, T = job
    setup(consts)
    sc.T = T
    return sc.amplitudes((SIM, "news", noise))


def sel_job(job):
    consts, noise, T, t0 = job
    setup(consts)
    sc.T = T
    ls, p = sc.select((SIM, "news", noise, t0))
    return ls, p


def summary(mm, floor, amp):
    m = sc.mm_scores(mm, floor)
    out = {f"mm_{k}": v for k, v in m.items()}
    for noise, a in zip(("WN", "GP"), amp):
        s = sc.as_scores(a)
        for model in ("PP1", "PP0", "222"):
            out[f"{noise}_{model}_5"], out[f"{noise}_{model}_exc"] = s[model][1], s[model][2]
    return out


def table(rows, keys):
    print(f"{'':44s} | mismatch: eq   vs0  | WN: PP1 5%  PP1 exc PP0 exc 222 exc | GP: PP1 5%  PP1 exc PP0 exc 222 exc")
    for name, r in zip(keys, rows):
        print(f"{name:44s} |          {r['mm_eq']:4.2f} {r['mm_vs0']:4.2f} | "
              + " | ".join(f"    {r[f'{n}_PP1_5']:+4.0f}    {r[f'{n}_PP1_exc']:5.2f}   {r[f'{n}_PP0_exc']:5.2f}   "
                           f"{r[f'{n}_222_exc']:5.2f}" for n in ("WN", "GP")))


if __name__ == "__main__":
    runs = cal.simulations()
    if os.path.exists(DATA):
        z = np.load(DATA, allow_pickle=True)
        data = list(zip(z["s"], z["n"], z["chif"]))
    else:
        with Pool(16) as pool:
            raw = pool.map(load, runs)
        obj = lambda k: np.array([r[k] for r in raw], dtype=object)
        np.savez(DATA, runs=runs, s=obj(0), n=obj(1), chif=[r[2] for r in raw])
        data = [tuple(r) for r in raw]

    # (a) calibrations
    keys = [f"{ms} | {T:g} | {t0k}" for ms in MODESETS for T in T_TRAIN for t0k in T0_SETS]
    cals = json.load(open(CAL_OUT)) if os.path.exists(CAL_OUT) else {}
    todo = [k for k in keys if k not in cals]
    if todo:
        with Pool(16) as pool:
            for key, x, c, c0 in pool.imap_unordered(calibrate, [(k, data) for k in todo]):
                cals[key] = dict(consts=x, cost=c, cost_qnm=c0)
                with open(CAL_OUT, "w") as f:
                    json.dump(cals, f, indent=1)
                print(f"calibrated {key}: {np.round(x, 5)}", flush=True)

    # score every calibration (Fig. 3, T_fit = 100; Fig. 5, WN and GP) and the fitting-window variants
    variants = {k: (cals[k]["consts"], 100.0) for k in keys}
    variants.update({f"paper news constants, T_fit = {T:g}": (PAPER_NEWS, T) for T in T_FIT})
    names = list(variants)
    if os.path.exists(SCORE_OUT):
        z = np.load(SCORE_OUT, allow_pickle=True)
        scores = dict(zip(z["names"], z["scores"]))
    else:
        scores = {}
    todo = [n for n in names if n not in scores]
    if todo:
        with Pool(16) as pool:
            mm = pool.map(mm_job, [variants[n] for n in todo], chunksize=1)
            amp = pool.map(as_job, [(variants[n][0], noise, variants[n][1]) for n in todo for noise in ("WN", "GP")],
                           chunksize=1)
        for i, n in enumerate(todo):
            scores[n] = summary(mm[i][0], mm[i][1], amp[2 * i:2 * i + 2])
        np.savez(SCORE_OUT, names=list(scores), scores=np.array(list(scores.values()), dtype=object))

    print("\n(a) training variants: constants, geometric-mean residual fraction (QNMs only -> with PP)")
    for k in keys:
        c = cals[k]
        a, b, g = c["consts"]
        print(f"{k:44s} | ({a:.4f}, {b:.4f}, {g:.5f}) | {c['cost_qnm']:.2e} -> {c['cost']:.2e}")
    print("\nscores on CCE:0010 news (mismatch log10 ratios, higher = bigger PP^(1) gain; '5%' = earliest t0 within 5% of"
          " the plateau from then on; exc = max |relative excursion| over t0 in [-10, 20])")
    table([scores[k] for k in keys], keys)
    print("\n(b) fitting window, paper news constants")
    fk = [f"paper news constants, T_fit = {T:g}" for T in T_FIT]
    table([scores[k] for k in fk], fk)

    # (b) Fig. 4 selection against the fitting window
    if "--select" in sys.argv:
        print("\n(b) Fig. 4 selection against the fitting window (paper news constants)")
        for T in T_FIT:
            for noise in ("WN", "GP"):
                path = FIT_OUT.format(f"T{T:g}_{noise}")
                if os.path.exists(path):
                    sel = json.load(open(path))
                else:
                    with Pool(16) as pool:
                        sel = pool.map(sel_job, [(PAPER_NEWS, noise, T, t0) for t0 in sc.SEL_T0])
                    with open(path, "w") as f:
                        json.dump(sel, f)
                s = sc.sel_scores(sel)
                print(f"T_fit = {T:3g} {noise}: PP1 {s['pp1']:.2f} (to {s['pp1_to']:+.0f})  PP0 {s['pp0']:.2f} "
                      f"(to {s['pp0_to']:+.0f})  PP1 w/o PP0 {s['only1']:.2f}  PP1 first {s['first']:.2f}  "
                      f"late terms {s['late']:.0f}", flush=True)

    # (a) Fig. 4 selection for chosen training variants (T_fit = 100)
    if "--select-cal" in sys.argv:
        print("\n(a) Fig. 4 selection for training variants (T_fit = 100)")
        for key in ("paper (220, 221, mirrors, 320) | 100 | -15..0", "220+221 | 15 | -15..0"):
            for noise in ("WN", "GP"):
                path = FIT_OUT.format(f"cal_{key.split(' |')[0].split(' (')[0]}_{key.split(' | ')[1]}_{noise}")
                if os.path.exists(path):
                    sel = json.load(open(path))
                else:
                    with Pool(16) as pool:
                        sel = pool.map(sel_job, [(cals[key]["consts"], noise, 100.0, t0) for t0 in sc.SEL_T0])
                    with open(path, "w") as f:
                        json.dump(sel, f)
                s = sc.sel_scores(sel)
                print(f"{key:44s} {noise}: PP1 {s['pp1']:.2f} (to {s['pp1_to']:+.0f})  PP0 {s['pp0']:.2f} "
                      f"(to {s['pp0_to']:+.0f})  PP1 w/o PP0 {s['only1']:.2f}  PP1 first {s['first']:.2f}  "
                      f"late terms {s['late']:.0f}", flush=True)

    # global strain calibration with the chosen training (paper modes, T = 100, t0 = -15..0): --global-strain
    if "--global-strain" in sys.argv:
        key = "strain | paper (220, 221, mirrors, 320) | 100 | -15..0"
        if key not in cals or "--refine" in sys.argv:   # --refine: restart the simplex from the stored result
            z = np.load(DATA_STRAIN, allow_pickle=True)
            sdata = list(zip(z["s"], z["h"], z["chif"]))
            start = tuple(cals[key]["consts"]) if key in cals else tuple(bayrnr.core.GDW)
            x, c, c0, nfev = calibrate_parallel(sdata, T0_SETS["-15..0"], 100.0, MODESETS["paper (220, 221, mirrors, 320)"],
                                                start)
            print(f"start {np.round(start, 5)}", flush=True)
            cals[key] = dict(consts=x, cost=c, cost_qnm=c0)
            with open(CAL_OUT, "w") as f:
                json.dump(cals, f, indent=1)
            print(f"{key}: {np.round(x, 5)}, residual {c0:.2e} -> {c:.2e} ({nfev} evaluations)", flush=True)
        else:
            print(key, cals[key])

    # per-run and per-window calibrations (paper modes, t0 = -15..0) in the format of results/1_calibration_fits.npz,
    # for 8_corner.py: --per-run --kind=news|strain --T=15|100 -> results/11_windows_fits_{kind}_T{T}.npz
    if "--per-run" in sys.argv:
        opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
        kind, T = opts.get("kind", "news"), float(opts.get("T", 100))
        ms = "paper (220, 221, mirrors, 320)"
        key = f"{ms} | {T:g} | -15..0"
        t0s = T0_SETS["-15..0"]
        if kind == "strain":
            if os.path.exists(DATA_STRAIN):
                z = np.load(DATA_STRAIN, allow_pickle=True)
                fit_data = list(zip(z["s"], z["h"], z["chif"]))
            else:
                with Pool(16) as pool:
                    raw = pool.map(load_strain, runs)
                np.savez(DATA_STRAIN, runs=runs, s=np.array([r[0] for r in raw], dtype=object),
                         h=np.array([r[1] for r in raw], dtype=object), chif=[r[2] for r in raw])
                fit_data = raw
        else:
            fit_data = data
        out = os.path.join(HERE, "results", f"11_windows_fits_{kind}_T{T:g}.npz")
        jobs = [(f"{ms} | {T:g} | w{t0:g}", [d], (t0,)) for d in fit_data for t0 in t0s] + \
               [(key, [d], t0s) for d in fit_data]
        with Pool(16) as pool:
            fits = pool.map(calibrate_on, jobs, chunksize=4)
        params = np.array([f[0] for f in fits])
        costs = np.array([f[1] for f in fits])
        n, k = len(fit_data), len(t0s)
        glob = cals[key]["consts"] if kind == "news" else (list(bayrnr.core.GDW) if T == 15 else
                                                           cals.get("strain | " + key, {}).get("consts"))
        np.savez(out, runs=runs, chif=[d[2] for d in fit_data], t0=list(t0s), T=T,
                 per_window=params[:n * k].reshape(n, k, 3), per_window_residual=costs[:n * k].reshape(n, k),
                 per_run=params[n * k:], per_run_residual=costs[n * k:], **({"global_fit": glob} if glob else {}))
        print(f"{kind} T = {T:g}: per-window medians", {t: np.round(np.median(params[:n * k].reshape(n, k, 3)[:, i], 0), 5).tolist()
                                                         for i, t in enumerate(t0s)})
