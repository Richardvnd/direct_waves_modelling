"""Fast (M, chi) posteriors for the GW250114 ringdown, with and without the tied Gaussian direct-wave term.

The same likelihood and priors as the LVK `ringdown` fits (rerun.py), on a grid instead of with NUTS. ringdown's model
is linear in the mode quadratures: component j adds, in each detector,

    env_j(t) [Fp (x1 cos + x2 sin) + Fc (x3 cos + x4 sin)](2 pi f_j t),   env_j = exp(-g_j t - gdot_j t^2 / 2),

with x ~ N(0, a_scale_j^2) and a_scale_j ~ U(0, a_scale_max). For fixed (M, chi, a_scale) the quadratures are
marginalised exactly, as ringdown does; the a_scale integrals are done on log-spaced nodes and (M, chi) on a grid with
ringdown's flat prior. The direct-wave component is the patched make_model(..., dw=True): f = 0.91 f_220,
g = 1.19 g_220 + gdot dw_dt, gdot = 0.008 / M^2, tied to the grid's (M, chi).

Data, noise (ACFs), antenna patterns and sample times are read from the LVK result files at each start time. The
columns are truncated T_KEEP after t0 (every mode on the grid has decayed by > e^-12), which only needs the top-left
block of the inverse covariance.

    fast_grid.py [MODEL ...] [--k K ...] [--dw both|yes|no|dwcal20|dwrec]

dwcal20 is the DW recalibrated on start times -20..0 (DW_VARIANTS). Writes results/grid/<MODEL>[_dw|_dwcal20]/t<K>.npz with the log posterior on the (M, chi) grid. One fit takes ~1-30 s.
"""

import argparse
import glob
import json
import os
import time

import h5py
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import qnm
import scipy.linalg

HERE = os.path.dirname(os.path.abspath(__file__))
LVK = os.path.join(HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_ringdown_results", "results")
OUT = os.path.join(HERE, "results", "grid")

T_MSUN = 4.925490947641267e-06
T0_REF = 1420878141.235932112
M_REF = 68.4089747
T_M = M_REF * T_MSUN
DW_F, DW_G, DW_GDOT = 0.91, 1.19, 0.008
# DW variants: f = a f_220, damping at the peak b g_220 + c / M, gdot = d / M^2. "dw" is the tied Gaussian (dw_term.py);
# "dwcal20" is the Gaussian recalibrated on NR start times -20..0 M_f (17_envelopes.py, "gauss": carrier 0.937 Re w_220,
# centre -18.5 M_f, width 11.6 M_f, so damping (s - s_c) / w^2 with constants not tied to the spin)
DW_VARIANTS = {"dw": (DW_F, DW_G, 0.0, DW_GDOT),
               "dwcal20": (0.93716633, 0.0, 18.50524041 / 11.6413299**2, 1 / 11.6413299**2),
               # "dwrec": the tied form recalibrated for remnant recovery (19_recalibrate_recovery.py)
               "dwrec": (0.93968542, 1.54733725, 0.0, 0.00631045),
               # the calibrations above were made on the news; GW data are strain. "dw_h": the tied DW as strain (the
               # same form refitted to the integral of the news term at chi_f = 0.68; ~1e-6 mismatch on s = -20..30)
               "dw_h": (0.8759, 1.2403, 0.0, 0.00834),
               # "dwrec_h": the tied form recalibrated for remnant recovery on the strain (19_recalibrate_recovery.py
               # strain)
               "dwrec_h": (0.91043, 1.72314, 0.0, 0.00794)}
T_KEEP = 0.2                                    # s of each column kept after t0
N_SCALE = 10                                    # a_scale nodes per component (converged to ~0.1 M_sun)
SCALE_RANGE = 1e-3                              # nodes from SCALE_RANGE a_scale_max to a_scale_max
M_GRID = np.arange(45.0, 100.0 + 1e-9, 0.5)
CHI_GRID = np.arange(0.0, 0.99 + 1e-9, 0.01)

# (l, m, n) of each mode and a_scale_max, as in the LVK config files
MODELS = {
    "220": ([(2, 2, 0)], 1e-19),
    "220+221": ([(2, 2, 0), (2, 2, 1)], 1e-19),
    "220+221+222": ([(2, 2, 0), (2, 2, 1), (2, 2, 2)], 5e-19),
    "220+440": ([(2, 2, 0), (4, 4, 0)], 1e-19),
}
# more overtones, with the 220+221+222 run's a_scale_max (not LVK runs)
for _n in range(3, 8):
    MODELS["+".join(f"22{i}" for i in range(_n + 1))] = ([(2, 2, i) for i in range(_n + 1)], 5e-19)
# 220+221 with the 220+221+222 a_scale_max, so that 220+221+DW matches 220+221+222 in parameters and priors
MODELS["220+221_hi"] = ([(2, 2, 0), (2, 2, 1)], 5e-19)
MAX_PRODUCT = 4                                 # components up to which the a_scale integral is a product grid
N_QMC = 4096                                    # Sobol points for the a_scale integral beyond that
# any LVK run at start time k holds the same data inputs; 220 goes to k = 30
DATA_DIRS = ["220/start0M_stop30M_step1M_T0.6s_ds4_PSDsrate4kHz", "220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz"]


def lvk_result_path(k):
    t0 = T0_REF + k * T_M
    for sub in DATA_DIRS:
        for path in glob.glob(os.path.join(LVK, sub, "engine", "*", "result.nc")):
            if abs(float(os.path.basename(os.path.dirname(path))) - t0) < 1e-6:
                return path
    raise FileNotFoundError(f"no LVK result at t0 = {k} t_M")


_segments = None


def gwosc_segments():
    """Segments rebuilt from GWOSC (gwosc_data.py), for start times the LVK release does not cover (t0 < t_peak)."""
    global _segments
    if _segments is None:
        import gwosc_data
        _segments = gwosc_data.Segments(lvk_result_path(0), T0_REF)
    return _segments


def segment(k, gwosc=None):
    """Times from each detector's t0, strain, ACFs and antenna patterns at start time k t_M.

    From the LVK result if there is one, otherwise (or with gwosc=True) from GWOSC.
    """
    try:
        path = None if gwosc else lvk_result_path(k)
    except FileNotFoundError:
        path = None
    if path:
        with h5py.File(path, "r") as f:
            cd = f["constant_data"]
            assert float(cd["scale"][0]) == 1.0
            times, acfs, fp, fc = cd["time"][:], cd["acf"][:], cd["fp"][:], cd["fc"][:]
            strain = f["observed_data"]["strain"][:]
    else:
        seg = gwosc_segments()
        times, strain = seg(T0_REF + k * T_M)
        acfs, fp, fc = seg.acfs, seg.fp, seg.fc
    return times, strain, acfs, fp, fc


def data(k, t_keep=T_KEEP, gwosc=None):
    """Per detector: times, the inverse-covariance block P, C^-1 y (both truncated) and the antenna patterns."""
    return prepare(*segment(k, gwosc), t_keep=t_keep)


def prepare(times, strain, acfs, fp, fc, t_keep=T_KEEP):
    """fast_grid.data from a segment's arrays (e.g. strain with an injection added)."""
    n = int(np.searchsorted(times[0], t_keep))
    out = dict(t=[], P=[], z=[], yy=0.0, fp=fp, fc=fc)
    for i in range(len(acfs)):
        cho = scipy.linalg.cho_factor(scipy.linalg.toeplitz(acfs[i]), lower=True)
        Cinv_y = scipy.linalg.cho_solve(cho, strain[i])
        Cinv = scipy.linalg.cho_solve(cho, np.eye(len(acfs[i]))[:, :n])[:n]
        out["t"].append(times[i, :n]); out["P"].append(Cinv); out["z"].append(Cinv_y[:n])
        out["yy"] += float(strain[i] @ Cinv_y)
    for key in ("t", "P", "z"):
        out[key] = jnp.asarray(np.array(out[key]))
    return out


def kerr_table(modes, chis=CHI_GRID):
    """M omega_lmn on the spin grid, (n_chi, n_modes)."""
    return np.array([[complex(qnm.modes_cache(s=-2, l=l, m=m, n=n)(a=min(c, 0.9999))[0]) for (l, m, n) in modes]
                     for c in chis])


def components(modes, dw, k, Ms=M_GRID, chis=CHI_GRID):
    """f (Hz), g (1/s), gdot (1/s^2) of each component at every grid point, each (n_M * n_chi, J)."""
    om = kerr_table(modes, chis)[None]                           # (1, n_chi, n_modes)
    M = (Ms * T_MSUN)[:, None, None]                              # (n_M, 1, 1) seconds
    f = np.broadcast_to(om.real / (2 * np.pi) / M, (len(Ms), len(chis), len(modes)))
    g = np.broadcast_to(-om.imag / M, f.shape)
    gd = np.zeros_like(f)
    if dw:
        a, b, c, d = DW_VARIANTS["dw" if dw is True else dw]
        gdot = d / M**2
        f = np.concatenate([f, a * f[..., :1]], axis=-1)
        g = np.concatenate([g, b * g[..., :1] + c / M + gdot * k * T_M], axis=-1)
        gd = np.concatenate([gd, np.broadcast_to(gdot, f[..., :1].shape)], axis=-1)
    J = f.shape[-1]
    return [np.ascontiguousarray(x.reshape(-1, J)) for x in (f, g, gd)]


@jax.jit
def gram(t, P, z, fp, fc, f, g, gd):
    """Gram matrix (B, 4J, 4J) and projection (B, 4J) of the whitened quadrature columns, summed over detectors.

    Quadrature order: [Fp cos_j, Fp sin_j]_j then [Fc cos_j, Fc sin_j]_j.
    """
    def one(ti, Pi, zi, fpi, fci):
        tt = ti[None, :, None]
        env = jnp.exp(-g[:, None, :] * tt - 0.5 * gd[:, None, :] * tt**2)
        ph = 2 * jnp.pi * f[:, None, :] * tt
        X = jnp.stack([env * jnp.cos(ph), env * jnp.sin(ph)], axis=-1).reshape(f.shape[0], ti.shape[0], -1)
        PX = jnp.einsum("nm,bmk->bnk", Pi, X)
        G = jnp.einsum("bnk,bnl->bkl", X, PX)
        b = jnp.einsum("bnk,n->bk", X, zi)
        F = jnp.array([fpi, fci])
        B, K = b.shape
        return ((jnp.outer(F, F)[None, :, None, :, None] * G[:, None, :, None, :]).reshape(B, 2 * K, 2 * K),
                (F[None, :, None] * b[:, None, :]).reshape(B, 2 * K))
    G = b = 0.0
    for i in range(t.shape[0]):
        Gi, bi = one(t[i], P[i], z[i], fp[i], fc[i])
        G, b = G + Gi, b + bi
    return G, b


def scale_nodes(a_max, J, n=None):
    """Log-spaced a_scale nodes and log weights of U(0, a_max) for each of J components, as a product grid.

    The first node also carries [0, SCALE_RANGE a_max]: an unconstrained component's likelihood is flat in a_scale
    there, and dropping that interval biases late-time 222 fits by ~1 M_sun (checked against the LVK NUTS runs).
    """
    x = np.linspace(np.log(SCALE_RANGE * a_max), np.log(a_max), n or N_SCALE)
    w = np.full(len(x), x[1] - x[0]); w[[0, -1]] /= 2
    logw = np.log(w) + x - np.log(a_max)                         # ds / a_max = e^x dx / a_max
    logw[0] = np.logaddexp(logw[0], np.log(SCALE_RANGE))
    grids = np.meshgrid(*[np.exp(x)] * J, indexing="ij")
    lw = np.meshgrid(*[logw] * J, indexing="ij")
    return np.stack([q.ravel() for q in grids], 1), np.sum([q.ravel() for q in lw], 0)


def qmc_nodes(a_max, J, n=N_QMC, power=4, seed=0):
    """Sobol nodes s_j = a_max v_j^power and log weights for the U(0, a_max)^J average over a_scale.

    ds / a_max = power v^(power - 1) dv, so the weight of each of the n points is prod_j power v_j^(power - 1) / n; the
    power concentrates points at small a_scale, where an unconstrained component's likelihood is flat.
    """
    from scipy.stats import qmc
    v = qmc.Sobol(J, scramble=True, seed=seed).random(n)
    return a_max * v**power, np.sum(np.log(power * v ** (power - 1)), 1) - np.log(n)


@jax.jit
def marginal(G, b, scales, logw):
    """log of the integral over a_scale of the quadrature-marginalised likelihood (up to -yy/2), (B,)."""
    K = G.shape[1]
    J = scales.shape[1]
    idx = jnp.tile(jnp.repeat(jnp.arange(J), 2), 2)              # component of each quadrature
    s = scales[:, idx]                                            # (S, K)

    def at(Gb):
        Gp, bp = Gb
        A = jnp.eye(K)[None] + s[:, :, None] * Gp[None] * s[:, None, :]
        L = jnp.linalg.cholesky(A)
        u = jax.scipy.linalg.solve_triangular(L, (s * bp[None])[..., None], lower=True)[..., 0]
        ll = 0.5 * jnp.sum(u**2, 1) - jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)), 1)
        return jax.scipy.special.logsumexp(ll + logw)
    return jax.lax.map(at, (G, b))


def fit(model, k, dw, batch=256, d=None, qmc=None):
    modes, a_max = MODELS[model]
    d = d or data(k)
    f, g, gd = components(modes, dw, k)
    if qmc or (qmc is None and f.shape[1] > MAX_PRODUCT):
        scales, logw = qmc_nodes(a_max, f.shape[1])
    else:
        scales, logw = scale_nodes(a_max, f.shape[1])
    scales, logw = jnp.asarray(scales), jnp.asarray(logw)
    out = []
    for i in range(0, len(f), batch):
        G, b = gram(d["t"], d["P"], d["z"], d["fp"], d["fc"], *(jnp.asarray(x[i:i + batch]) for x in (f, g, gd)))
        out.append(np.asarray(marginal(G, b, scales, logw)))
    logp = np.concatenate(out).reshape(len(M_GRID), len(CHI_GRID)) - 0.5 * d["yy"]
    return logp


def save(model, k, dw, logp, runtime):
    name = model + ("" if not dw else "_dw" if dw is True else "_" + dw)
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    path = os.path.join(OUT, name, f"t{k:g}.npz")
    np.savez(path, logp=logp, M=M_GRID, chi=CHI_GRID, runtime=runtime,
             settings=json.dumps(dict(T_KEEP=T_KEEP, N_SCALE=N_SCALE, SCALE_RANGE=SCALE_RANGE)))
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=list(MODELS))
    p.add_argument("--k", type=float, nargs="*", default=list(range(0, 21)))
    p.add_argument("--dw", choices=["both", "yes", "no"] + [v for v in DW_VARIANTS if v != "dw"], default="both")
    a = p.parse_args()
    dws = {"both": (False, True), "yes": (True,), "no": (False,)}.get(a.dw, (a.dw,))
    for k in a.k:
        d = data(k)
        for model in a.models:
            for dw in dws:
                tic = time.time()
                logp = fit(model, k, dw, d=d)
                path = save(model, k, dw, logp, time.time() - tic)
                print(f"{model}{'' if not dw else '+DW' if dw is True else '+' + dw} t0 = {k:g} t_M: {time.time() - tic:.1f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
