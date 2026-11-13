"""Spin-weighted global calibration of the PP^(1) constants: as the T = 100 M_f strain calibration of 11_windows.py
(--global-strain: paper QNMs, t0 = -15..0 M_f), but with each run weighted by w_i = p_astro(chi_i) / p_train(chi_i), so
that the catalog's remnant-spin distribution is mapped onto a Gaussian p_astro centred on the equal-mass, non-spinning
remnant spin (0.69, width 0.1). p_train is a Gaussian KDE of the catalog spins. Caches results/13_spin_weighting.json.

python 13_spin_weighting.py [--kind=strain|news] [--mu=0.69] [--width=0.1]"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, norm

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("windows11", os.path.join(HERE, "11_windows.py"))
w11 = importlib.util.module_from_spec(spec)
sys.modules["windows11"] = w11            # so that the worker processes can unpickle its functions
_argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(w11)
sys.argv = _argv

OUT = os.path.join(HERE, "results", "13_spin_weighting.json")
QNMS = w11.MODESETS["paper (220, 221, mirrors, 320)"]
T0S = w11.T0_SETS["-15..0"]
T = 100.0
WORKERS = 8


def weights(chi, mu, width):
    """p_astro / p_train at each run's spin, normalised to a mean of 1."""
    w = norm.pdf(chi, mu, width) / gaussian_kde(chi)(chi)
    return w / w.mean()


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    kind, mu, width = opts.get("kind", "strain"), float(opts.get("mu", 0.69)), float(opts.get("width", 0.1))
    z = np.load(w11.DATA_STRAIN if kind == "strain" else w11.DATA, allow_pickle=True)
    data = list(zip(z["s"], z["h"] if kind == "strain" else z["n"], z["chif"]))
    chi = np.array(z["chif"], float)
    w = weights(chi, mu, width)
    print(f"{kind}: {len(chi)} runs, effective number of runs {w.sum() ** 2 / np.sum(w ** 2):.1f}", flush=True)

    cals = json.load(open(w11.CAL_OUT))
    unweighted = cals[("strain | " if kind == "strain" else "") + "paper (220, 221, mirrors, 320) | 100 | -15..0"]["consts"]
    key = f"{kind} | mu={mu:g} | width={width:g}"
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if key not in out:
        with Pool(WORKERS, initializer=w11._init, initargs=(data, T0S, T, QNMS)) as pool:
            def f(x):
                per_run = np.array(pool.map(w11._run_cost, [(i, tuple(x)) for i in range(len(data))])).mean(axis=1)
                return float(np.sum(w * per_run) / np.sum(w))
            res = minimize(f, unweighted, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000))
        out[key] = dict(consts=[float(v) for v in res.x], cost=float(np.exp(res.fun)), unweighted=unweighted,
                        n_eff=float(w.sum() ** 2 / np.sum(w ** 2)), nfev=int(res.nfev))
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)
    r = out[key]
    print(f"{key}: unweighted {np.round(r['unweighted'], 5)} -> weighted {np.round(r['consts'], 5)} "
          f"({r.get('nfev', '?')} evaluations)")
