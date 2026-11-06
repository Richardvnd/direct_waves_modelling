"""What is the second component in GW250114's ringdown? The 220 fixed, one free damped sinusoid searched for.

The 220 has the IMR remnant's frequency and damping (M = 68.41 Msun, chi = 0.68), its amplitude free. The second
component is a damped sinusoid of free frequency f and damping rate g = 1 / tau, on a grid with a flat prior in (f, g).
Both have ringdown's generic polarisations and the a_scale ~ U(0, A_MAX) prior, marginalised as in fast_grid.py.
The posterior on (f, g) at each start time is then compared with the 221 and with the tied Gaussian DW at the IMR
remnant. The DW's damping rate grows in time (g_DW(t0) = 1.19 g_220 + gdot t0), so a constant-damping sinusoid can
only track it on average over the window.

Injections: the same search on noise-free data equal to the best fit (posterior-mean quadratures) of 220 + 221 or
220 + DW at that start time, to show where each hypothesis puts the free mode. With C^-1 h ~ P h on the kept samples
(the signals have decayed by then), the injection is z = P h, yy = h P h.

Also stored: the log evidence of 220 alone, 220 + 221 and 220 + DW at the IMR remnant, and of 220 + free (averaged
over the flat prior on the grid), with the same a_scale prior.

    fast_freefreq.py [--k K ...] [--a-max A] [--wide] [--fix-dw] [--dw-variant V]
        default t0 = 0..15 t_M, A = 1e-19 as the LVK 220+221 runs; --wide: the F_WIDE x G_WIDE grid; V
        (fg.DW_VARIANTS) sets the DW of the evidences and injections

--fix-dw [--dw-variant dwcal20]: is there a 221 underneath? The 220 and the DW are both fixed at the IMR remnant (amplitudes free) and the
free sinusoid is searched for on the F_MEDIUM x G_MEDIUM grid (default t0 = -10..15). Injections: the best fits of
220 + DW + 221 and of 220 + DW alone (the null). Evidences: 220 + DW, 220 + DW + 221 and 220 + DW + free.

Writes results/freefreq/a<A>[_wide][_<V>] or a<A>_fix<V> (_fixdw for the tied DW)/t<K>.npz.
"""

import argparse
import multiprocessing
import os

import numpy as np
from scipy.special import logsumexp

import fast_grid as fg

M_IMR, CHI_IMR = fg.M_REF, 0.68
F_GRID = np.arange(100.0, 600.0 + 1e-9, 2.0)           # Hz
G_GRID = np.arange(50.0, 2000.0 + 1e-9, 10.0)          # 1/s; tau from 0.5 to 20 ms
# --wide: f up to the 2048 Hz Nyquist frequency of the downsampled data, tau from 0.1 ms (under one 0.24 ms sample)
# to 50 ms
F_WIDE = np.arange(20.0, 2000.0 + 1e-9, 4.0)
G_WIDE = np.arange(20.0, 10000.0 + 1e-9, 10.0)
# --fix-dw: a medium grid (three components cost ~10x two), tau from 0.2 to 50 ms
F_MEDIUM = np.arange(50.0, 1000.0 + 1e-9, 3.0)
G_MEDIUM = np.arange(20.0, 5000.0 + 1e-9, 10.0)
OUT = os.path.join(fg.HERE, "results", "freefreq")


def kerr_hz(modes):
    """f (Hz) and g (1/s) of each mode at the IMR remnant."""
    om = fg.kerr_table(modes, [CHI_IMR])[0]
    M = M_IMR * fg.T_MSUN
    return om.real / (2 * np.pi * M), -om.imag / M


def dw_hz(k, variant="dw"):
    """f, g at t0 = k t_M and gdot of the DW at the IMR remnant (as fast_grid.components; variant: fg.DW_VARIANTS)."""
    f, g = kerr_hz([(2, 2, 0)])
    a, b, c, d = fg.DW_VARIANTS[variant]
    M = M_IMR * fg.T_MSUN
    gdot = d / M**2
    return a * f[0], b * g[0] + c / M + gdot * k * fg.T_M, gdot


def log_like(d, f, g, gd, a_max, batch=512):
    """Marginal log likelihood of components (f, g, gd), each (B, J)."""
    scales, logw = (np.asarray(x) for x in fg.scale_nodes(a_max, f.shape[1]))
    out = []
    for i in range(0, len(f), batch):
        G, b = fg.gram(d["t"], d["P"], d["z"], d["fp"], d["fc"], *(x[i:i + batch] for x in (f, g, gd)))
        out.append(np.asarray(fg.marginal(G, b, scales, logw)))
    return np.concatenate(out) - 0.5 * d["yy"]


def mean_quadratures(d, f, g, gd, a_max):
    """Posterior-mean quadratures for fixed components (as fast_grid_waveforms.reconstruct), (4J,)."""
    G, b = (np.asarray(x[0]) for x in fg.gram(d["t"], d["P"], d["z"], d["fp"], d["fc"], f, g, gd))
    J = f.shape[1]
    scales, logw = fg.scale_nodes(a_max, J)
    s = scales[:, np.tile(np.repeat(np.arange(J), 2), 2)]
    ll, xs = [], []
    for si in s:
        L = np.linalg.cholesky(np.eye(len(b)) + si[:, None] * G * si[None])
        v = np.linalg.solve(L, si * b)
        ll.append(0.5 * v @ v - np.sum(np.log(np.diag(L))))
        xs.append(si * np.linalg.solve(L.T, v))
    w = np.exp(np.array(ll) + logw - np.max(np.array(ll) + logw))
    return (w / w.sum()) @ np.array(xs)


def inject(d, f, g, gd, x):
    """Noise-free data equal to components (f, g, gd) (each (1, J)) with quadratures x, in fast_grid.data's form."""
    J = f.shape[1]
    z, yy = [], 0.0
    for i in range(d["t"].shape[0]):
        t = np.asarray(d["t"][i])[:, None]
        env = np.exp(-g * t - 0.5 * gd * t**2)
        X = np.stack([env * np.cos(2 * np.pi * f * t), env * np.sin(2 * np.pi * f * t)], -1).reshape(len(t), -1)
        h = float(d["fp"][i]) * X @ x[:2 * J] + float(d["fc"][i]) * X @ x[2 * J:]
        Ph = np.asarray(d["P"][i]) @ h
        z.append(Ph); yy += h @ Ph
    return dict(d, z=np.array(z), yy=yy)


def one(job):
    k, a_max, f_grid, g_grid, variant = job
    d = fg.data(k)
    f220, g220 = kerr_hz([(2, 2, 0)])
    F, Gm = np.meshgrid(f_grid, g_grid, indexing="ij")
    n = F.size
    f = np.c_[np.full(n, f220[0]), F.ravel()]
    g = np.c_[np.full(n, g220[0]), Gm.ravel()]
    logp = log_like(d, f, g, np.zeros_like(f), a_max).reshape(F.shape)
    fq, gq = kerr_hz([(2, 2, 0), (2, 2, 1)])
    fdw, gdw, gdot = dw_hz(k, variant)
    one_ = lambda *cols: float(log_like(d, *(np.array([c]) for c in zip(*cols)), a_max)[0])
    lnz = {"220": one_((f220[0], g220[0], 0.0)),
           "220+221": one_((f220[0], g220[0], 0.0), (fq[1], gq[1], 0.0)),
           "220+DW": one_((f220[0], g220[0], 0.0), (fdw, gdw, gdot)),
           "220+free": float(logsumexp(logp) - np.log(n))}
    inj = {}
    for name, cols in (("221", ((f220[0], g220[0], 0.0), (fq[1], gq[1], 0.0))),
                       ("DW", ((f220[0], g220[0], 0.0), (fdw, gdw, gdot)))):
        fi, gi, gdi = (np.array([c]) for c in zip(*cols))
        di = inject(d, fi, gi, gdi, mean_quadratures(d, fi, gi, gdi, a_max))
        inj[name] = log_like(di, f, g, np.zeros_like(f), a_max).reshape(F.shape)
    i, j = np.unravel_index(np.argmax(logp), logp.shape)
    print(f"t0 = {k:+g} t_M: MAP f = {f_grid[i]:.0f} Hz, tau = {1e3 / g_grid[j]:.2f} ms; ln Z - ln Z_220:",
          {m: round(z - lnz["220"], 1) for m, z in lnz.items()}, flush=True)
    return k, logp, lnz, inj


def one_fixdw(job):
    """As one(), with the DW fixed alongside the 220."""
    k, a_max, f_grid, g_grid, variant = job
    d = fg.data(k)
    fq, gq = kerr_hz([(2, 2, 0), (2, 2, 1)])
    fdw, gdw, gdot = dw_hz(k, variant)
    base = [(fq[0], g_q0 := gq[0], 0.0), (fdw, gdw, gdot)]
    F, Gm = np.meshgrid(f_grid, g_grid, indexing="ij")
    n = F.size
    f = np.c_[np.full(n, fq[0]), np.full(n, fdw), F.ravel()]
    g = np.c_[np.full(n, g_q0), np.full(n, gdw), Gm.ravel()]
    gd = np.c_[np.zeros(n), np.full(n, gdot), np.zeros(n)]
    logp = log_like(d, f, g, gd, a_max).reshape(F.shape)
    one_ = lambda *cols: float(log_like(d, *(np.array([c]) for c in zip(*cols)), a_max)[0])
    with221 = base + [(fq[1], gq[1], 0.0)]
    lnz = {"220+DW": one_(*base), "220+DW+221": one_(*with221), "220+DW+free": float(logsumexp(logp) - np.log(n))}
    inj = {}
    for name, cols in (("221", with221), ("null", base)):
        fi, gi, gdi = (np.array([c]) for c in zip(*cols))
        di = inject(d, fi, gi, gdi, mean_quadratures(d, fi, gi, gdi, a_max))
        inj[name] = log_like(di, f, g, gd, a_max).reshape(F.shape)
    i, j = np.unravel_index(np.argmax(logp), logp.shape)
    print(f"fix-dw t0 = {k:+g} t_M: MAP f = {f_grid[i]:.0f} Hz, tau = {1e3 / g_grid[j]:.2f} ms; ln Z - ln Z_220+DW:",
          {m: round(z - lnz["220+DW"], 1) for m, z in lnz.items()}, flush=True)
    return k, logp, lnz, inj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, nargs="*")
    ap.add_argument("--a-max", type=float, default=1e-19)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--fix-dw", action="store_true")
    ap.add_argument("--dw-variant", default="dw", choices=list(fg.DW_VARIANTS))
    a = ap.parse_args()
    if a.fix_dw:
        f_grid, g_grid, worker = F_MEDIUM, G_MEDIUM, one_fixdw
        tag = "_fixdw" if a.dw_variant == "dw" else "_fix" + a.dw_variant
        ks = a.k or list(range(-10, 16))
    else:
        f_grid, g_grid = (F_WIDE, G_WIDE) if a.wide else (F_GRID, G_GRID)
        tag = ("_wide" if a.wide else "") + ("" if a.dw_variant == "dw" else "_" + a.dw_variant)
        worker, ks = one, a.k or list(range(0, 16))
    out = os.path.join(OUT, f"a{a.a_max:g}{tag}")
    os.makedirs(out, exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(min(12, len(ks))) as pool:
        jobs = [(k, a.a_max, f_grid, g_grid, a.dw_variant) for k in ks]
        for k, logp, lnz, inj in pool.imap_unordered(worker, jobs):
            np.savez(os.path.join(out, f"t{k:g}.npz"), logp=logp, f=f_grid, g=g_grid, k=k, a_max=a.a_max,
                     lnz_models=list(lnz), lnz=list(lnz.values()), **{f"logp_inj{m}": v for m, v in inj.items()})


if __name__ == "__main__":
    main()
