"""Ringdown analogue of the pSEOBNR (220) deviation test (Fig. 9 of arXiv:2607.19293), for GW250114.

pSEOBNRv5PHM puts fractional deviations on the fundamental, f_220 = f_GR (1 + df), tau_220 = tau_GR (1 + dtau), and
gets the remnant (hence f_GR, tau_GR) from the inspiral, which breaks the df-M degeneracy of ringdown-only fits. Here
the remnant is likewise taken from the IMR posterior (N_IMR samples of the NRSur7dq4 final mass and spin, detector
frame): the likelihood on a (df, dtau) grid is averaged over them. Only the 220 deviates; the 221 and the DW stay tied
to the GR remnant. Same likelihood, priors and a_scale marginalisation as fast_grid.py (a_scale_max of the 220+221+222
runs for the models with more than two components).

    fast_deviation.py [MODEL ...] [--k K ...] [--dw-variant dw|dwcal20|dwrec]
        MODEL: 220, 220+221, 220+DW, 220+221+DW (default all); default t0 = -10, -5, 0, 3, 6 t_M

Writes results/deviation/<MODEL>[_<variant>]/t<K>.npz with the log posterior on the grid.

The 221 test (models 220+d221, 220+d221+DW): the analogue of the LVK ringdown 220+d221 runs of GW250114, with
deviations on the 221 instead, in ringdown's convention f_221 = f_Kerr e^df, g_221 = g_Kerr e^dg on their prior
ranges (DF221, DG221); the 220 and the DW stay tied to the remnant. The LVK runs have (M, chi) free (rerun.py
220+d221 [--dw] does that with NUTS); here the remnant is again from the IMR posterior.
"""

import argparse
import multiprocessing
import os

import h5py
import numpy as np
from scipy.special import logsumexp

import fast_grid as fg

DF = np.linspace(-0.3, 0.3, 121)
DTAU = np.linspace(-0.6, 1.0, 81)
N_IMR = 64
OUT = os.path.join(fg.HERE, "results", "deviation")
PE = os.path.join(fg.HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_bilby", "bilby-NRSur7dq4_prod",
                  "pesummary", "samples", "posterior_samples.h5")
MODELS = {"220": ([0], False), "220+221": ([0, 1], False), "220+DW": ([0], True), "220+221+DW": ([0, 1], True),
          "220+d221": ([0, 1], False), "220+d221+DW": ([0, 1], True)}
DF221 = np.linspace(-0.8, 0.8, 81)
DG221 = np.linspace(-0.5, 0.5, 51)


def grid(model):
    """The deviation grid of a model: (df, dtau) of the 220, or (df, dg) of the 221."""
    return (DF221, DG221) if "d221" in model else (DF, DTAU)


def imr_samples(n=N_IMR, seed=0):
    with h5py.File(PE, "r") as f:
        pe = f["bilby-NRSur7dq4_prod/posterior_samples"][:]
    idx = np.random.default_rng(seed).choice(len(pe), n, replace=False)
    return pe["final_mass"][idx], pe["final_spin"][idx]


def kerr_si(n, M, chi):
    om = complex(fg.qnm.modes_cache(s=-2, l=2, m=2, n=n)(a=min(chi, 0.9999))[0])
    Ms = M * fg.T_MSUN
    return om.real / (2 * np.pi * Ms), -om.imag / Ms


def components(model, k, M, chi, variant):
    """f, g, gd (each (n_grid, J)) on the (df, dtau) grid at one remnant."""
    overtones, dw = MODELS[model]
    dF, dT = np.meshgrid(*grid(model), indexing="ij")
    f220, g220 = kerr_si(0, M, chi)
    if "d221" in model:
        f221, g221 = kerr_si(1, M, chi)
        cols = [(f220, g220, 0.0), (f221 * np.exp(dF.ravel()), g221 * np.exp(dT.ravel()), 0.0)]
    else:
        cols = [(f220 * (1 + dF.ravel()), g220 / (1 + dT.ravel()), 0.0)]
        for n in overtones[1:]:
            fn, gn = kerr_si(n, M, chi)
            cols.append((fn, gn, 0.0))
    if dw:
        a, b, c, d = fg.DW_VARIANTS[variant]
        Ms = M * fg.T_MSUN
        gdot = d / Ms**2
        cols.append((a * f220, b * g220 + c / Ms + gdot * k * fg.T_M, gdot))
    n = dF.size
    return [np.ascontiguousarray(np.stack([np.broadcast_to(c[i], (n,)) for c in cols], 1)) for i in range(3)]


def one(job):
    model, k, variant = job
    import jax.numpy as jnp

    d = fg.data(k)
    J = len(MODELS[model][0]) + MODELS[model][1]
    a_max = 1e-19 if J <= 2 else 5e-19
    scales, logw = (jnp.asarray(x) for x in fg.scale_nodes(a_max, J))
    logp = []
    for M, chi in zip(*imr_samples()):
        f, g, gd = components(model, k, M, chi, variant)
        out = []
        for i in range(0, len(f), 512):
            G, b = fg.gram(d["t"], d["P"], d["z"], d["fp"], d["fc"], *(jnp.asarray(x[i:i + 512]) for x in (f, g, gd)))
            out.append(np.asarray(fg.marginal(G, b, scales, logw)))
        logp.append(np.concatenate(out) - 0.5 * d["yy"])
    gx, gy = grid(model)
    logp = logsumexp(np.array(logp), axis=0).reshape(len(gx), len(gy)) - np.log(N_IMR)
    name = model + ("" if not MODELS[model][1] or variant == "dw" else "_" + variant)
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    np.savez(os.path.join(OUT, name, f"t{k:g}.npz"), logp=logp, df=gx, dtau=gy, k=k)
    p = np.exp(logp - logp.max()); p /= p.sum()
    print(f"{name} t0 = {k:+g}: df = {p.sum(1) @ gx:+.3f}, d{'g' if 'd221' in model else 'tau'} = {p.sum(0) @ gy:+.3f}, "
          f"ln Z = {logsumexp(logp):.1f}", flush=True)
    return name, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=[m for m in MODELS if "d221" not in m])
    ap.add_argument("--k", type=float, nargs="*", default=[-10, -5, 0, 3, 6])
    ap.add_argument("--dw-variant", default="dw", choices=list(fg.DW_VARIANTS))
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    jobs = [(m, k, a.dw_variant) for m in a.models for k in a.k]
    with multiprocessing.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        list(pool.imap_unordered(one, jobs))


if __name__ == "__main__":
    main()
