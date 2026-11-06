"""Free-frequency fits of the (2,2) news over the aligned runs of arXiv:2610.25176 (App. A) plus the CCE runs.

At each start time and QNM content the extra damped term's likelihood is evaluated on a coarse grid over the complex
plane and then on a fine grid around its maximum. For the model comparison, the evidence of the free term (uniform prior
over the coarse grid's region) is set against the evidence of simply adding the next prograde overtone instead. Times are in M_f (t = 0 at the strain peak) and converted to the
simulation's units for BayRNR. Writes results/2_catalogue/<sim>.pkl.

    python 2_catalogue.py [worker index] [number of workers]
"""

import os
import sys
import time
import traceback

import numpy as np

import core

T0S = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]       # M_f after the strain peak
TS = [15.0, 40.0]                                       # window lengths (M_f)
EXTRA = [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]
CONTENTS = {"S1": [(2, 2, n, 1) for n in range(2)] + EXTRA}      # the paper's Bayesian check (n <= 1)
CONTENTS.update({f"n{N}": [(2, 2, n, 1) for n in range(N + 1)] + EXTRA for N in (2, 3, 4, 6)})
NEXT = {"S1": 2, "n2": 3, "n3": 4, "n4": 5, "n6": 7}               # the overtone each content would add next
COARSE = core.frequency_grid(re=(0.1, 1.3), im=(0.0, 1.2), n=(121, 121))
FINE_HALF, FINE_N = 0.02, 41
OUT = os.path.join(core.RESULTS, "2_catalogue")


def fine_grid(centre):
    x = np.linspace(centre[0] - FINE_HALF, centre[0] + FINE_HALF, FINE_N)
    y = np.linspace(max(centre[1] - FINE_HALF, 0.0), centre[1] + FINE_HALF, FINE_N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()]), x, y


def run(sim):
    wf, K = core.load(sim), core.noise(sim)
    Mf = wf.Mf
    out = dict(sim=sim, Mf=Mf, chif=wf.chif, t0=T0S, T=TS, contents=CONTENTS, fits={})
    for name, modes in CONTENTS.items():
        for T in TS:
            for t0 in T0S:
                term = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, K)
                g = term(COARSE[0])
                best = COARSE[0][np.argmax(g["dlogL"])]
                th, x, y = fine_grid(best)
                f = term(th)
                w_next = core.kerr((2, 2, NEXT[name], 1), wf.chif)
                nxt = term(np.array([[w_next.real, -w_next.imag]]))
                i = int(np.argmax(f["dlogL"]))
                out["fits"][(name, T, t0)] = dict(
                    coarse_dchi2=g["dchi2"].astype(np.float32), coarse_dlogL=g["dlogL"].astype(np.float32),
                    fine_x=x, fine_y=y, fine_dchi2=f["dchi2"], fine_dlogL=f["dlogL"],
                    best=th[i], best_amp=f["amplitude"][i], best_dchi2=f["dchi2"][i],
                    chi2_qnm=g["chi2_qnm"], n_data=g["n_data"], prior_sd=g["prior_sd"],
                    logZ_free=float(np.logaddexp.reduce(g["dlogL"]) - np.log(len(g["dlogL"]))),
                    logZ_next=float(nxt["dlogL"][0]), dchi2_next=float(nxt["dchi2"][0]))
    return out


if __name__ == "__main__":
    worker, n_workers = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    os.makedirs(OUT, exist_ok=True)
    sims = core.aligned_ids()
    for sim in sims[worker::n_workers]:
        path = os.path.join(OUT, f"{sim.split(':')[-1]}.pkl")
        if os.path.exists(path):
            continue
        tic = time.time()
        try:
            core.save(run(sim), path)
            print(f"{sim} done ({time.time() - tic:.0f} s)", flush=True)
        except Exception:
            print(f"{sim} FAILED\n{traceback.format_exc()}", flush=True)
