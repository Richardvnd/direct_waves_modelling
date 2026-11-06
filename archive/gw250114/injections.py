"""Would a first overtone be visible underneath the DW at GW250114's SNR? NR and null injections into off-source noise.

Signals:
  NR    SXS:BBH:0305 (q = 1.2, chi_f = 0.69; GW250114: q ~ 1, chi_f = 0.68), l <= 4 strain modes, detector-frame total
        mass so that M_f = 68.41 Msun, theta_jn of the IMR max-likelihood sample. Its overall complex amplitude (distance,
        phase and polarisation angle together) is the least-squares fit to the GW250114 data in the t0 = K_FIT segment,
        so the injection is NR's best match to the event.
  null  the best fit of 220 + DW (no 221) to the data at each t0 (fast_freefreq.mean_quadratures).
Noise: off-source GWOSC segments conditioned as gwosc_data.Segments, at DELTAS s from the event, plus zero noise.

At each t0 = K t_M the analyses of fast_freefreq.py run on (signal + noise): ln Z at the injection's true remnant (NR) or
IMR (null) of 220, 220+221, 220+DW, 220+DW+221, and the free second-mode search with the 220 fixed. The same for the
GW250114 data (signal "data", the same analyses on the event itself). Writes results/injections/<signal>_<noise>.npz
(<noise>: zero or the offset in s) and results/injections/data.npz.

    injections.py [--signals NR null data] [--ks K ...] [--procs P]
"""

import argparse
import multiprocessing
import os
from math import comb, factorial

import numpy as np

import fast_freefreq as ff
import fast_grid as fg
from fast_deviation import PE

DELTAS = [-280, -230, -180, -130, -80, 80, 130, 180, 230, 280]      # s from the event, off-source noise
KS = list(range(-10, 11))
K_FIT = -10
SIM = "SXS:BBH:0305"
OUT = os.path.join(fg.HERE, "results", "injections")
F_GRID, G_GRID = ff.F_GRID, ff.G_GRID


def sYlm(s, l, m, theta, phi):
    """Spin-weighted spherical harmonic (Goldberg et al. 1967, the convention of SXS and LAL)."""
    out = 0.0
    for r in range(l - s + 1):
        k = r + s - m
        if k < 0 or k > l + s:
            continue
        out += comb(l - s, r) * comb(l + s, k) * (-1) ** (l - r - s) / np.tan(theta / 2) ** (2 * r + s - m)
    norm = np.sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1) / (4 * np.pi * factorial(l + s) * factorial(l - s)))
    return (-1) ** m * norm * np.sin(theta / 2) ** (2 * l) * out * np.exp(1j * m * phi)


_nr = {}


def nr_complex():
    """(t in s from the peak, H = h+ - i hx at unit amplitude scale and theta_jn), from SXS strain modes l <= 4."""
    cache = os.path.join(OUT, "nr_0305.npz")
    if not _nr and os.path.exists(cache):
        _nr.update({k: v[()] for k, v in np.load(cache).items()})
    if not _nr:
        import sys
        sys.path.insert(0, os.path.dirname(fg.HERE))
        import core
        import h5py

        wf = core.load(SIM, kind="strain")
        with h5py.File(PE, "r") as f:
            pe = f["bilby-NRSur7dq4_prod/posterior_samples"][:]
        theta = float(pe["theta_jn"][np.argmax(pe["log_likelihood"])])
        H = sum(np.asarray(wf[lm]) * sYlm(-2, lm[0], lm[1], theta, 0.0) for lm in wf.spherical_modes if lm[0] <= 4)
        M_tot = fg.M_REF / wf.Mf                               # detector-frame total mass, Msun
        _nr.update(t=np.asarray(wf.times) * M_tot * fg.T_MSUN, H=H, chif=wf.chif, theta=theta, M_tot=M_tot)
        os.makedirs(OUT, exist_ok=True)
        np.savez(cache, **_nr)                                 # sxs.load needs the network for its catalogue
    return _nr


def nr_strain(times, k, fp, fc, A):
    """Detector strain of A H at each detector's sample times (from its t0 = k t_M after the peak), zero after NR."""
    nr = nr_complex()
    out = []
    for i in range(times.shape[0]):
        t = times[i] + k * fg.T_M
        H = A * (np.interp(t, nr["t"], nr["H"].real, right=0.0) + 1j * np.interp(t, nr["t"], nr["H"].imag, right=0.0))
        out.append(fp[i] * H.real - fc[i] * H.imag)          # h+ = Re H, hx = -Im H
    return np.array(out)


def nr_amplitude():
    """Least-squares complex A of the NR signal against the GW250114 data at t0 = K_FIT."""
    times, strain, acfs, fp, fc = fg.segment(K_FIT)
    d = fg.prepare(times, strain, acfs, fp, fc)
    n = d["t"].shape[1]
    u, v = nr_strain(times, K_FIT, fp, fc, 1.0), nr_strain(times, K_FIT, fp, fc, 1j)
    P = [np.asarray(x) for x in d["P"]]
    z = [np.asarray(x) for x in d["z"]]
    G = np.array([[sum(a[i, :n] @ P[i] @ b[i, :n] for i in range(2)) for b in (u, v)] for a in (u, v)])
    b = np.array([sum(a[i, :n] @ z[i] for i in range(2)) for a in (u, v)])
    x = np.linalg.solve(G, b)
    return complex(x[0], x[1])


_segs = {}


def noise(delta, k):
    """Off-source (times, strain, acfs, fp, fc) delta s from the event, at start time k; delta None: zero noise."""
    import gwosc_data

    if delta not in _segs:
        seg = gwosc_data.Segments(fg.lvk_result_path(0), fg.T0_REF)
        if delta is not None:
            seg.raw = {ifo: gwosc_data.raw(ifo, fg.T0_REF + delta) for ifo in seg.ifos}
        _segs[delta] = seg
    seg = _segs[delta]
    times, strain = seg(fg.T0_REF + (delta or 0.0) + k * fg.T_M)
    if delta is None:
        strain = np.zeros_like(strain)
    return times, strain, seg.acfs, seg.fp, seg.fc


def analyse(d, k, chi):
    """ln Z of the fixed-remnant models and the free second-mode log posterior, as fast_freefreq.one."""
    ff.CHI_IMR = chi
    f220, g220 = ff.kerr_hz([(2, 2, 0)])
    fq, gq = ff.kerr_hz([(2, 2, 0), (2, 2, 1)])
    fdw, gdw, gdot = ff.dw_hz(k)
    one_ = lambda *cols: float(ff.log_like(d, *(np.array([c]) for c in zip(*cols)), 1e-19)[0])
    q220, q221, qdw = (f220[0], g220[0], 0.0), (fq[1], gq[1], 0.0), (fdw, gdw, gdot)
    lnz = {"220": one_(q220), "220+221": one_(q220, q221), "220+DW": one_(q220, qdw),
           "220+DW+221": one_(q220, qdw, q221)}
    F, Gm = np.meshgrid(F_GRID, G_GRID, indexing="ij")
    f = np.c_[np.full(F.size, f220[0]), F.ravel()]
    g = np.c_[np.full(F.size, g220[0]), Gm.ravel()]
    logp = ff.log_like(d, f, g, np.zeros_like(f), 1e-19).reshape(F.shape)
    return lnz, logp


def one(job):
    signal, delta, k, A = job
    if signal == "data":
        lnz, logp = analyse(fg.data(k), k, 0.68)
        return signal, delta, k, lnz, logp
    times, strain, acfs, fp, fc = noise(delta, k)
    if signal == "NR":
        chi = nr_complex()["chif"]
        h = nr_strain(times, k, fp, fc, A)
    else:
        # the best-fit 220 + DW of the data at this t0 (IMR remnant), through fast_freefreq.inject's columns
        chi = 0.68
        ff.CHI_IMR = chi
        f220, g220 = ff.kerr_hz([(2, 2, 0)])
        fdw, gdw, gdot = ff.dw_hz(k)
        fi, gi, gdi = (np.array([c]) for c in zip((f220[0], g220[0], 0.0), (fdw, gdw, gdot)))
        x = ff.mean_quadratures(fg.data(k), fi, gi, gdi, 1e-19)
        J = 2
        h = []
        for i in range(2):
            t = times[i][:, None]
            env = np.exp(-gi * t - 0.5 * gdi * t**2)
            X = np.stack([env * np.cos(2 * np.pi * fi * t), env * np.sin(2 * np.pi * fi * t)], -1).reshape(len(t), -1)
            h.append(fp[i] * X @ x[:2 * J] + fc[i] * X @ x[2 * J:])
        h = np.array(h)
    d = fg.prepare(times, strain + h, acfs, fp, fc)
    lnz, logp = analyse(d, k, chi)
    return signal, delta, k, lnz, logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", nargs="*", default=["NR", "null"])
    ap.add_argument("--ks", type=float, nargs="*", default=KS)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    A = nr_amplitude() if "NR" in a.signals else None
    print("NR amplitude", A, flush=True)
    jobs = [(s, delta, k, A) for s in a.signals for delta in ([None] if s == "data" else [None] + DELTAS) for k in a.ks]
    res = {}
    with multiprocessing.get_context("spawn").Pool(a.procs) as pool:
        for s, delta, k, lnz, logp in pool.imap_unordered(one, jobs):
            res.setdefault((s, delta), {})[k] = (lnz, logp)
            if len(res[(s, delta)]) == len(a.ks):
                ks = sorted(res[(s, delta)])
                name = "data" if s == "data" else f"{s}_{'zero' if delta is None else f'{delta:+d}'}"
                np.savez(os.path.join(OUT, name + ".npz"), k=ks, f=F_GRID, g=G_GRID, A=A if A is not None else 0,
                         lnz_models=list(res[(s, delta)][ks[0]][0]),
                         lnz=np.array([list(res[(s, delta)][x][0].values()) for x in ks]),
                         logp=np.array([res[(s, delta)][x][1] for x in ks]))
                z = np.array([list(res[(s, delta)][x][0].values()) for x in ks])
                print(f"{name}: ln B(DW vs 221) at k=0: {z[ks.index(0), 2] - z[ks.index(0), 1]:+.1f}; "
                      f"ln B(+221 | DW) at k=0: {z[ks.index(0), 3] - z[ks.index(0), 2]:+.1f}", flush=True)


if __name__ == "__main__":
    main()
