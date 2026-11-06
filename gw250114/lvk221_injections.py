"""Would the LVK 221 be seen on top of the DW? Injections of the 221 that the LVK ringdown 220+221 fit measures.

The 221 (and, in version a, the 220) is a draw from the LVK ringdown 220+221 posterior at t0 = T_LVK t_M (data
release; there the 221 amplitude is self-consistent and non-zero at 3.5 sigma, arXiv:2509.08099), rebuilt from its
own f, g and quadratures in ringdown's convention (h+ = apx cos + apy sin, hx = acx cos + acy sin of 2 pi f t, times
e^{-g t}, t from each detector's t0; this convention fits their data better than the alternatives by > 150 in
ln L) and continued to every start time as the pure damped sinusoid it is modelled as.

Signals:
  a     LVK 220 + 221 (the same draw), nothing else: their model.
  b     LVK 221 + the 220 + DW fitted (posterior mean, IMR remnant) to the GW250114 data minus that 221 at each t0:
        the DW and their 221 together, with data-like total power.
  b_lo  b with the posterior draw whose 221 amplitude is the 5th percentile: the weakest 221 they allow.
Noise: off-source GWOSC segments DELTAS s from the event (one draw per segment for a and b), plus zero noise.
Analysis: injections.analyse, i.e. exactly what was run on the data (results/injections/data.npz).

    lvk221_injections.py [--signals a b b_lo] [--ks K ...] [--procs P]

Writes results/lvk221/<signal>_<noise>.npz as injections.py.
"""

import argparse
import glob
import multiprocessing
import os

import h5py
import numpy as np

import fast_freefreq as ff
import fast_grid as fg
import injections as inj

T_LVK = 6
KS = [-5, -3, 0, 1, 2, 3, 4, 6, 8, 10]
# every 20 s of the GWOSC file with complete data in both detectors, at least 60 s from the event
DELTAS = list(range(-285, -64, 20)) + list(range(75, 936, 20))
N_ZERO = 10
OUT = os.path.join(fg.HERE, "results", "lvk221")
LVK_DIR = os.path.join(fg.HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_ringdown_results", "results",
                       "220+221", "start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz", "engine")
KEYS = ("f", "g", "apx", "apy", "acx", "acy", "a")


def lvk_posterior():
    """{key: (n, 2)} of the LVK 220+221 posterior at t0 = T_LVK t_M."""
    for path in glob.glob(os.path.join(LVK_DIR, "*", "result.nc")):
        if abs((float(os.path.basename(os.path.dirname(path))) - fg.T0_REF) / fg.T_M - T_LVK) < 0.05:
            with h5py.File(path) as f:
                return {k: f["posterior"][k][:].reshape(-1, 2) for k in KEYS}
    raise FileNotFoundError(T_LVK)


def draws(n, seed=0):
    post = lvk_posterior()
    idx = np.random.default_rng(seed).choice(len(post["f"]), n, replace=False)
    lo = int(np.argmin(abs(post["a"][:, 1] - np.quantile(post["a"][:, 1], 0.05))))
    return [{k: v[i] for k, v in post.items()} for i in idx], {k: v[lo] for k, v in post.items()}


def lvk_strain(times, k, fp, fc, s, modes):
    """Detector strain of the LVK modes `modes` of draw s on segment times (from each detector's t0 at k t_M)."""
    out = np.zeros_like(times)
    for i in range(times.shape[0]):
        t = times[i] + (k - T_LVK) * fg.T_M
        for j in modes:
            env = np.exp(-s["g"][j] * t)
            c, sn = env * np.cos(2 * np.pi * s["f"][j] * t), env * np.sin(2 * np.pi * s["f"][j] * t)
            out[i] += fp[i] * (s["apx"][j] * c + s["apy"][j] * sn) + fc[i] * (s["acx"][j] * c + s["acy"][j] * sn)
    return out


def fitted_220dw(k, s, times, fp, fc):
    """The 220 + DW (IMR remnant) fitted to the data minus the LVK 221 of draw s, on the given segment times."""
    t_d, y_d, acfs, fp_d, fc_d = fg.segment(k)
    d = fg.prepare(t_d, y_d - lvk_strain(t_d, k, fp_d, fc_d, s, [1]), acfs, fp_d, fc_d)
    ff.CHI_IMR = 0.68
    f220, g220 = ff.kerr_hz([(2, 2, 0)])
    fi, gi, gdi = (np.array([c]) for c in zip((f220[0], g220[0], 0.0), ff.dw_hz(k)))
    x = ff.mean_quadratures(d, fi, gi, gdi, 1e-19)
    h = []
    for i in range(2):
        t = times[i][:, None]
        env = np.exp(-gi * t - 0.5 * gdi * t**2)
        X = np.stack([env * np.cos(2 * np.pi * fi * t), env * np.sin(2 * np.pi * fi * t)], -1).reshape(len(t), -1)
        h.append(fp[i] * X @ x[:4] + fc[i] * X @ x[4:])
    return np.array(h)


def one(job):
    signal, delta, k, s = job
    times, strain, acfs, fp, fc = inj.noise(None if isinstance(delta, tuple) else delta, k)
    if signal == "a":
        h = lvk_strain(times, k, fp, fc, s, [0, 1])
    else:
        h = lvk_strain(times, k, fp, fc, s, [1]) + fitted_220dw(k, s, times, fp, fc)
    d = fg.prepare(times, strain + h, acfs, fp, fc)
    lnz, logp = inj.analyse(d, k, 0.68)
    return signal, delta, k, lnz, logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", nargs="*", default=["a", "b", "b_lo"])
    ap.add_argument("--ks", type=float, nargs="*", default=KS)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    noisy, lo = draws(len(DELTAS))
    zero, _ = draws(N_ZERO, seed=1)
    jobs = []
    for sig in a.signals:
        for n, delta in enumerate(DELTAS):
            jobs += [(sig, delta, k, lo if sig == "b_lo" else noisy[n]) for k in a.ks]
        for n in range(1 if sig == "b_lo" else N_ZERO):
            jobs += [(sig, ("zero", n), k, lo if sig == "b_lo" else zero[n]) for k in a.ks]
    print(f"{len(jobs)} jobs; 221 amplitude at t0 = {T_LVK}: draws median {np.median([s['a'][1] for s in noisy]):.2e}, "
          f"5th percentile draw {lo['a'][1]:.2e}", flush=True)
    res = {}
    with multiprocessing.get_context("spawn").Pool(a.procs) as pool:
        for sig, delta, k, lnz, logp in pool.imap_unordered(one, jobs):
            res.setdefault((sig, delta), {})[k] = (lnz, logp)
            if len(res[(sig, delta)]) == len(a.ks):
                ks = sorted(res[(sig, delta)])
                tag = f"zero{delta[1]}" if isinstance(delta, tuple) else f"{delta:+d}"
                z = np.array([list(res[(sig, delta)][x][0].values()) for x in ks])
                np.savez(os.path.join(OUT, f"{sig}_{tag}.npz"), k=ks, f=inj.F_GRID, g=inj.G_GRID,
                         lnz_models=list(res[(sig, delta)][ks[0]][0]), lnz=z,
                         logp=np.array([res[(sig, delta)][x][1] for x in ks]))
                print(f"{sig}_{tag}: ln B(+221 | DW) at t0 = 0, 3: {z[ks.index(0), 3] - z[ks.index(0), 2]:+.1f}, "
                      f"{z[ks.index(3), 3] - z[ks.index(3), 2]:+.1f}", flush=True)


if __name__ == "__main__":
    main()
