"""Per-simulation Bayesian free-frequency fits for the hierarchical study: the extra term as the Gaussian-envelope
model (G1, w(s) = w_p - i GDOT s, w_p free) and, for comparison, as a damped sinusoid (D), on the (2,2) news with the
GP noise model and analytically marginalised amplitudes (core.ExtraTerm).

Contents: S0 = (2,2,0,+-) + (3,2,0); S1 = S0 + (2,2,1,+-). Start times t0 in T0S (M_f from the strain peak), window T.
Likelihood on a coarse grid of (Re w, -Im w) and on a fine grid around its maximum (uniform prior over the coarse box).
For G1, w is the frequency at the strain peak; for D, the (constant) frequency.

    python 13_hierarchical_fits.py [worker index] [number of workers]

Writes results/13_hierarchical/<sim>.pkl.
"""

import os
import sys
import time
import traceback

import numpy as np

import core

T0S = [-5.0, 0.0, 5.0]
T = 40.0
GDOT = 0.008
EXTRA = [(2, 2, 0, -1), (3, 2, 0, 1)]
CONTENTS = {"S0": [(2, 2, 0, 1)] + EXTRA, "S1": [(2, 2, 0, 1), (2, 2, 1, 1), (2, 2, 1, -1)] + EXTRA}
COARSE = {"G1": core.frequency_grid(re=(0.1, 1.3), im=(-0.2, 1.0), n=(121, 121)),
          "D": core.frequency_grid(re=(0.1, 1.3), im=(0.0, 1.2), n=(121, 121))}
FINE_HALF, FINE_N = 0.03, 61
OUT = os.path.join(core.RESULTS, "13_hierarchical")


def thetas(model, p):
    z = np.zeros(len(p))
    return np.column_stack([p[:, 0], p[:, 1], z, z + (GDOT if model == "G1" else 0.0)])


def fine_grid(centre):
    x = np.linspace(centre[0] - FINE_HALF, centre[0] + FINE_HALF, FINE_N)
    y = np.linspace(centre[1] - FINE_HALF, centre[1] + FINE_HALF, FINE_N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()]), x, y


def run(sim):
    wf, K = core.load(sim), core.noise(sim)
    Mf = wf.Mf
    out = dict(sim=sim, Mf=Mf, chif=wf.chif, w220=core.kerr((2, 2, 0, 1), wf.chif), fits={})
    for name, modes in CONTENTS.items():
        for t0 in T0S:
            term = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, K, term=core.chirped)
            for model, (grid, gx, gy) in COARSE.items():
                g = term(thetas(model, grid))
                best = grid[np.argmax(g["dlogL"])]
                th, x, y = fine_grid(best)
                f = term(thetas(model, th))
                out["fits"][(name, t0, model)] = dict(
                    coarse_x=gx, coarse_y=gy, coarse_dlogL=g["dlogL"].astype(np.float32),
                    fine_x=x, fine_y=y, fine_dlogL=f["dlogL"], chi2_qnm=g["chi2_qnm"],
                    best=th[int(np.argmax(f["dlogL"]))], best_dchi2=float(f["dchi2"].max()))
    return out


if __name__ == "__main__":
    worker, n_workers = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    os.makedirs(OUT, exist_ok=True)
    done = {f[:-4] for f in os.listdir(os.path.join(core.RESULTS, "2_catalogue"))}
    sims = [s for s in core.aligned_ids() if s.split(":")[-1] in done]      # runs whose GP noise model works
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
