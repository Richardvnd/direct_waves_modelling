"""Does a fixed complex frequency describe the extra term, or does it evolve? Amplitude stability, and a linearly
evolving frequency as the alternative.

For each run, content and window, at each t0:
  damped   one complex frequency (best of a coarse grid, refined by Nelder-Mead on the profile chi^2);
  chirped  w(s) = w_p + wdot s from the strain peak (core.chirped), multi-start + Nelder-Mead;
  LR       the damped term held at the light-ring line (amplitude only).
Amplitudes are referred to the strain peak (t = 0). Writes results/5_time_dependence_<sim>.pkl.
"""

import sys

import numpy as np
from scipy.optimize import minimize

import core

SIMS = sys.argv[1:] or ["SXS:BBH:2208", "SXS:BBH:2480", "SXS:BBH:0186", "SXS:BBH:2486", "SXS:BBH:2483",
                        "SXS:BBH:0201", "SXS:BBH:2156", "SXS:BBH:2160", "SXS:BBH:0293", "SXS:BBH_ExtCCE:0001",
                        "SXS:BBH_ExtCCE:0004", "SXS:BBH_ExtCCE:0010"]
CONTENTS = {
    "S1": [(2, 2, 0, 1), (2, 2, 0, -1), (2, 2, 1, 1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n2": [(2, 2, n, 1) for n in range(3)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
}
TS = [15.0, 30.0]
T0S = np.arange(-6.0, 16.1, 1.0)
COARSE = core.frequency_grid(re=(0.1, 1.3), im=(0.0, 1.2), n=(121, 121))[0]
RNG = np.random.default_rng(0)


def nelder(f, x0, scale):
    simplex = [x0] + [x0 + s * e for s, e in zip(scale, np.eye(len(x0)))]
    return minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-7, fatol=1e-10,
                                                               maxiter=4000, maxfev=8000))


for sim in SIMS:
    wf, K = core.load(sim), core.noise(sim)
    Mf, chif = wf.Mf, wf.chif
    lr = core.dw_lr(chif)
    out = dict(sim=sim, Mf=Mf, chif=chif, lr=lr, t0=T0S, rows={})
    for name, modes in CONTENTS.items():
        for T in TS:
            for t0 in T0S:
                damped = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, K, term=core.damped_t0)
                chi2 = damped.chi2_qnm
                g = damped(COARSE)
                x0 = COARSE[np.argmax(g["dchi2"])]
                rd = nelder(lambda p: -damped(p[None])["dchi2"][0] / chi2, x0, [0.005, 0.005])
                wd = rd.x
                ad = damped(wd[None])["amplitude"][0] * np.exp(1j * (wd[0] - 1j * wd[1]) * t0)
                gl = damped(np.array([[lr.real, -lr.imag]]))
                al = gl["amplitude"][0] * np.exp(1j * lr * t0)

                chirp = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, K, term=core.chirped)
                starts = np.column_stack([wd[0] + RNG.uniform(-0.15, 0.15, 4096), np.abs(wd[1] + RNG.uniform(-0.15, 0.15, 4096)),
                                          RNG.uniform(-0.04, 0.04, 4096), RNG.uniform(-0.04, 0.04, 4096)])
                starts[0] = [wd[0], wd[1], 0.0, 0.0]
                gc = chirp(starts)
                best = []
                for k in np.argsort(-gc["dchi2"])[:4]:
                    best.append(nelder(lambda p: -chirp(p[None])["dchi2"][0] / chi2, starts[k], [0.005, 0.005, 0.002, 0.002]))
                rc = min(best, key=lambda r: r.fun)
                wc = rc.x
                s0 = t0
                ac = chirp(wc[None])["amplitude"][0] * np.exp(1j * ((wc[0] - 1j * wc[1]) * s0 + 0.5 * (wc[2] - 1j * wc[3]) * s0**2))
                out["rows"][(name, T, t0)] = dict(chi2_qnm=chi2, n_data=damped.n_data,
                                                  damped=wd, damped_frac=-rd.fun, damped_amp0=ad,
                                                  lr_frac=gl["dchi2"][0] / chi2, lr_amp0=al,
                                                  chirped=wc, chirped_frac=-rc.fun, chirped_amp0=ac)
            print(sim, name, T, flush=True)
    core.save(out, f"5_time_dependence_{sim.split(':')[-1]}.pkl")
