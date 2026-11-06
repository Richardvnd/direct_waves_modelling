"""Free-frequency likelihood over the complex plane for a few runs: how the best extra term depends on t0, T and the QNM
content. Writes results/1_explore_<sim>.pkl."""

import sys
import time

import numpy as np

import core

SIMS = sys.argv[1:] or ["SXS:BBH_ExtCCE:0004", "SXS:BBH_ExtCCE:0010", "SXS:BBH:2483", "SXS:BBH:0305"]
T0S = np.arange(-10.0, 20.1, 1.0)
TS = [15.0, 40.0]
CONTENTS = {
    "S1": [(2, 2, 0, 1), (2, 2, 0, -1), (2, 2, 1, 1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n2": [(2, 2, n, 1) for n in range(3)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n3": [(2, 2, n, 1) for n in range(4)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n5": [(2, 2, n, 1) for n in range(6)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n7": [(2, 2, n, 1) for n in range(8)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
}
THETAS, X, Y = core.frequency_grid(re=(0.1, 1.3), im=(0.0, 1.0), n=(121, 101))

for sim in SIMS:
    tic = time.time()
    wf, K = core.load(sim), core.noise(sim)
    out = dict(sim=sim, Mf=wf.Mf, chif=wf.chif, x=X, y=Y, t0=T0S, T=TS, contents=CONTENTS, grids={})
    for name, modes in CONTENTS.items():
        for T in TS:
            for t0 in T0S:
                g = core.extra_term_grid(wf, modes, t0, T, K, THETAS)
                out["grids"][(name, T, t0)] = dict(dchi2=g["dchi2"].astype(np.float32), dlogL=g["dlogL"].astype(np.float32),
                                                   chi2_qnm=g["chi2_qnm"], n_data=g["n_data"],
                                                   amp=g["amplitude"].astype(np.complex64))
        print(f"{sim} {name} ({time.time() - tic:.0f} s)", flush=True)
    core.save(out, f"1_explore_{sim.split(':')[-1]}.pkl")
