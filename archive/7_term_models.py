"""Which shape for the extra term? Damped exponential against Gaussian-envelope (growing damping rate) terms.

All terms are A exp(-i int w(s) ds) with one complex amplitude; s in M_f from the strain peak.
  D   damped:     w = w_p                                   (Re w_p, -Im w_p)                 2 parameters
  G1  Gaussian:   w = w_p - i gdot s, gdot = GDOT fixed     (Re w_p, -Im w_p)                 2 parameters
  G2  Gaussian:   w = w_p - i gdot s                        (Re w_p, -Im w_p, gdot)           3 parameters
  C   chirplet:   w = w_p + (wdot_r - i gdot) s             (Re w_p, -Im w_p, wdot_r, gdot)   4 parameters
G1 is a sine-Gaussian (Gabor) wavelet with width 1/sqrt(gdot) centred at s = -gamma_p/gdot.

For each run, content, T and t0: best parameters (grid, then Nelder-Mead), the fraction of the QNM-only chi^2 left,
the log evidence ratio against QNMs only (Laplace approximation, uniform priors on the box below) and the amplitude
referred to the peak. Writes results/7_term_models_<sim>.pkl.
"""

import sys

import numpy as np
from scipy.optimize import minimize

import core

SIMS = sys.argv[1:]
CONTENTS = {
    "S1": [(2, 2, 0, 1), (2, 2, 0, -1), (2, 2, 1, 1), (2, 2, 1, -1), (3, 2, 0, 1)],
    "n2": [(2, 2, n, 1) for n in range(3)] + [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)],
}
TS = [15.0, 30.0]
T0S = [-5.0, 0.0, 5.0, 10.0]
GDOT = 0.008
BOX = dict(re=(0.1, 1.3), gamma=(-0.1, 1.2), gdot=(0.0, 0.03), wdot=(-0.02, 0.02))
WP = core.frequency_grid(re=BOX["re"], im=BOX["gamma"], n=(61, 66))[0]


def thetas(model, p):
    """Map a model's parameters to the 4 parameters of core.chirped."""
    p = np.atleast_2d(p)
    z = np.zeros(len(p))
    return {"D": lambda: np.column_stack([p[:, 0], p[:, 1], z, z]),
            "G1": lambda: np.column_stack([p[:, 0], p[:, 1], z, z + GDOT]),
            "G2": lambda: np.column_stack([p[:, 0], p[:, 1], z, p[:, 2]]),
            "C": lambda: np.column_stack([p[:, 0], p[:, 1], p[:, 3], p[:, 2]])}[model]()


VOLUME = {"D": 2, "G1": 2, "G2": 3, "C": 4}
LOGVOL = {k: np.log(np.ptp(BOX["re"]) * np.ptp(BOX["gamma"]) * (np.ptp(BOX["gdot"]) if n > 2 else 1)
                    * (np.ptp(BOX["wdot"]) if n > 3 else 1)) for k, n in VOLUME.items()}


def nelder(f, x0, scale):
    simplex = [x0] + [x0 + s * e for s, e in zip(scale, np.eye(len(x0)))]
    return minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-6, fatol=1e-4,
                                                               maxiter=6000, maxfev=12000))


def laplace(f, x, h):
    """log int exp(f) around the maximum x (f = dlogL), by a finite-difference Hessian."""
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    sign, logdet = np.linalg.slogdet(-H)
    if sign <= 0:
        return np.nan
    return f(x) + 0.5 * k * np.log(2 * np.pi) - 0.5 * logdet


for sim in SIMS:
    wf, K = core.load(sim), core.noise(sim)
    Mf, chif = wf.Mf, wf.chif
    out = dict(sim=sim, Mf=Mf, chif=chif, lr=core.light_ring(chif), rows={})
    for name, modes in CONTENTS.items():
        for T in TS:
            for t0 in T0S:
                term = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, K, term=core.chirped)
                chi2 = term.chi2_qnm
                logL = lambda model, p: float(term(thetas(model, p))["dlogL"][0])
                row = dict(chi2_qnm=chi2, n_data=term.n_data)
                g = {m: term(thetas(m, WP))["dlogL"] for m in ("D", "G1")}
                starts = {"D": WP[np.argmax(g["D"])], "G1": WP[np.argmax(g["G1"])]}
                for model in ("D", "G1", "G2", "C"):
                    if model in ("D", "G1"):
                        x0s = [starts[model]]
                    elif model == "G2":
                        x0s = [np.r_[starts["G1"], GDOT], np.r_[starts["D"], 0.001], np.r_[row["G1"]["p"], GDOT]]
                    else:
                        x0s = [np.r_[row["G2"]["p"], w] for w in (-0.005, 0.0, 0.005)]
                    scale = [0.005, 0.005, 0.002, 0.002][:VOLUME[model]]
                    res = min((nelder(lambda p: -logL(model, p), np.asarray(x0, float), scale) for x0 in x0s),
                              key=lambda r: r.fun)
                    p = res.x
                    r = term(thetas(model, p))
                    th = thetas(model, p)[0]
                    w_p, wdot = th[0] - 1j * th[1], th[2] - 1j * th[3]
                    amp0 = r["amplitude"][0] * np.exp(1j * (w_p * t0 + 0.5 * wdot * t0**2))
                    row[model] = dict(p=p, dlogL=-res.fun, frac_left=1 - r["dchi2"][0] / chi2,
                                      logZ=laplace(lambda q: logL(model, q), p, [1e-4] * VOLUME[model]) - LOGVOL[model],
                                      amp0=amp0)
                out["rows"][(name, T, t0)] = row
                print(sim, name, T, t0, {m: round(row[m]["frac_left"], 6) for m in ("D", "G1", "G2", "C")}, flush=True)
    core.save(out, f"7_term_models_{sim.split(':')[-1]}.pkl")
