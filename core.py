"""Settings and helpers shared by the numbered scripts. Imported before numpy, it limits each process to one BLAS / XLA
thread: the fits are small, and parallel workers otherwise oversubscribe the cores."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import json
import pickle

import bayrnr
import numpy as np

CCE = os.environ.get("DW_CCE", "/data/rvnd2-2/CCE_data/superrest_data")   # superrest-frame Ext-CCE data
# Spin-weighted DW constants (alpha, beta, gamma) from 0_calibration.py; full precision in results/0_calibration.json.
DW_STRAIN = (0.8545, 0.6480, 0.00877)
DW_NEWS = (0.8822, 0.6146, 0.00787)
bayrnr.core.GDW = DW_STRAIN

# Defaults: CCE:0001 strain, pretrained white-noise model. Override with e.g. DW_SIM=0010 DW_NOISE=GP DW_KIND=news.
SIM = os.environ.get("DW_SIM", "0001")
NOISE = os.environ.get("DW_NOISE", "WN")       # WN or GP
KIND = os.environ.get("DW_KIND", "strain")     # strain or news
if KIND == "news":
    bayrnr.core.GDW = DW_NEWS
TAG = "".join(f"_{v}" for v, d in ((SIM, "0001"), (NOISE, "WN"), (KIND, "strain")) if v != d)   # figure suffix


def load_cce(number, kind="news", lev=5):
    """bayrnr.Waveform of SXS:BBH_ExtCCE:`number` (superrest frame, Lev`lev` R2), t = 0 at the (2,2) strain peak.
    An "SXS:..." id loads that extrapolated catalog run instead (`lev` 5 / 4 = its highest / next resolution)."""
    if number.startswith("SXS:"):
        import sxs

        return bayrnr.load_sxs(f"{number}/Lev{sorted(sxs.load(number).lev_numbers)[lev - 6]}", kind=kind)
    stem = f"{CCE}/SXS:BBH_ExtCCE_superrest:{number}/SXS:BBH_ExtCCE_superrest:{number}_Lev{lev}_R2"
    h = pickle.load(open(f"{stem}_h.pickle", "rb"))
    d = h if kind == "strain" else pickle.load(open(f"{stem}_{kind}.pickle", "rb"))
    meta = json.load(open(f"{stem}_metadata.json"))
    t = np.asarray(d["times"]) - h["times"][np.argmax(np.abs(h[(2, 2)]))]
    return bayrnr.Waveform(t, {lm: np.asarray(v) for lm, v in d.items() if lm != "times"}, Mf=meta["M_f"],
                           chif=np.linalg.norm(meta["chi_f"]), kind=kind)


def abs_real(h, depth=0.03):
    """|Re h| for a log plot, with the dips at its zero crossings floored at `depth` |h|."""
    h = np.asarray(h)
    return np.maximum(np.abs(h.real), depth * np.abs(h))


def dw0(chif, m=2):
    """M_f omega of the DW with gamma = 0: alpha m Omega_LR - i beta lambda, (alpha, beta) from bayrnr.core.GDW."""
    alpha, beta, _ = bayrnr.core.GDW
    lr = bayrnr.kerr.omega_light_ring(m, chif)
    return alpha * lr.real + 1j * beta * lr.imag


def aligned_lower(main, lower, mode=(2, 2), window=(-90.0, -40.0)):
    """`lower`'s `mode` on `main`'s times, shifted in time and phase to best match `main` over `window` (t / M_f).
    Returns (h_lower, dt, phi); a constant time and phase offset is not an error for fits with free amplitudes."""
    from scipy.optimize import minimize_scalar

    t, a = main.times, np.asarray(main[mode])
    tl, yl = lower.times, np.asarray(lower[mode])
    shifted = lambda dt: np.interp(t, tl + dt, yl.real) + 1j * np.interp(t, tl + dt, yl.imag)
    w = (t >= window[0] * main.Mf) & (t <= window[1] * main.Mf)

    def misfit(dt):
        b = shifted(dt)[w]
        phi = np.angle(np.vdot(b, a[w]))
        return np.sum(np.abs(a[w] - np.exp(1j * phi) * b) ** 2), phi

    dt = minimize_scalar(lambda x: misfit(x)[0], bounds=(-1.0, 1.0), method="bounded", options=dict(xatol=1e-7)).x
    phi = misfit(dt)[1]
    return np.exp(1j * phi) * shifted(dt), float(dt), float(phi)

