"""Code shared between the numbered scripts."""

import json
import pickle

import bayrnr
import numpy as np

CCE = "/data/rvnd2-2/CCE_data/superrest_data"


def light_ring(chif, m=2):
    """m Omega_LR - i lambda of the prograde equatorial photon orbit (copied from direct_waves_LR/core.py)."""
    r_ph = 2 * (1 + np.cos((2 / 3) * np.arccos(-chif)))
    b_ph = (-2 * chif + r_ph * np.sqrt(chif**2 + r_ph**2 - 2 * r_ph)) / (r_ph - 2)
    delta = r_ph**2 - 2 * r_ph + chif**2
    rpp = 2 * chif**2 - 2 * b_ph**2 + 12 * r_ph**2
    dtdsigma = (chif**2 * r_ph + 2 * chif**2 - 2 * chif * b_ph + r_ph**3) / (r_ph * delta)
    return m / (r_ph**1.5 + chif) - 1j * np.sqrt(rpp / (2 * r_ph**4)) / dtdsigma


def lrdw(chif, m=2):
    """M_f omega of the light-ring direct wave, 0.7283 m Omega_LR - 0.6842 i lambda (arXiv:2610.25176)."""
    lr = light_ring(chif, m)
    return 0.7283 * lr.real + 0.6842j * lr.imag


def horizon(chif, m=2):
    """M_f omega of the original (horizon) direct wave, m Omega_H - i kappa (copied from archive/core.py)."""
    r_plus = 1 + np.sqrt(1 - chif**2)
    return m * chif / (2 * r_plus) - 1j * np.sqrt(1 - chif**2) / (2 * r_plus)


def load_cce(number, kind="news", lev=5):
    """bayrnr.Waveform of SXS:BBH_ExtCCE:`number` (e.g. "0010"): superrest frame, Lev5 R2, t = 0 at the (2,2) strain
    peak, the frame and resolution BayRNR's pretrained GP noise models assume (`lev` = 4 for the next resolution down)."""
    stem = f"{CCE}/SXS:BBH_ExtCCE_superrest:{number}/SXS:BBH_ExtCCE_superrest:{number}_Lev{lev}_R2"
    h = pickle.load(open(f"{stem}_h.pickle", "rb"))
    d = h if kind == "strain" else pickle.load(open(f"{stem}_{kind}.pickle", "rb"))
    meta = json.load(open(f"{stem}_metadata.json"))
    t = np.asarray(d["times"]) - h["times"][np.argmax(np.abs(h[(2, 2)]))]
    return bayrnr.Waveform(t, {lm: np.asarray(v) for lm, v in d.items() if lm != "times"}, Mf=meta["M_f"],
                           chif=np.linalg.norm(meta["chi_f"]), kind=kind)


def abs_real(h, depth=0.03):
    """|Re h| for a log-scale plot, with the dips at the zero crossings of Re h cut off at `depth` times the envelope
    |h| (so each dip is at most a factor 1 / depth deep instead of going to zero)."""
    h = np.asarray(h)
    return np.maximum(np.abs(h.real), depth * np.abs(h))


def pp0(chif, m=2):
    """M_f omega^(0)_PP, the zeroth-order (s = 0) term of the prompt part (PP; "GDW" in BayRNR): alpha m Omega_LR - i beta
    lambda with the calibrated (alpha, beta) of bayrnr.core.GDW. On its own it is the damped sinusoid PP^(0)."""
    alpha, beta, _ = bayrnr.core.GDW
    lr = light_ring(chif, m)
    return alpha * lr.real + 1j * beta * lr.imag


def rational_filter(t, y, omegas, t_taper=50.0, pad_factor=2, compensate=True):
    """Complex `y` (uniform `t`) with every mode in `omegas` removed by the rational filter (Ma et al.
    arXiv:2207.10870); copied from direct_waves_LR/core.py. The start is tapered over `t_taper`; `compensate` undoes the
    filter's group delay and phase."""
    y = np.asarray(y, dtype=complex).copy()
    taper = t < t[0] + t_taper
    if taper.any():
        y[taper] *= (np.cos(np.pi * np.arange(taper.sum())[::-1] / taper.sum()) + 1) / 2
    n = len(t)
    y = np.concatenate([y, np.zeros(n * (pad_factor - 1), dtype=complex)])
    freqs = 2 * np.pi * np.fft.fftfreq(len(y), d=t[1] - t[0])
    spectrum = np.fft.fft(y)
    phase_shift = time_shift = 0.0
    for omega in omegas:
        spectrum *= (freqs + omega) / (freqs + np.conj(omega))
        phase_shift += np.angle(omega / np.conj(omega))
        time_shift += np.abs(2 * np.imag(omega) / np.conj(omega) ** 2)
    if compensate:
        spectrum *= np.exp(-1j * freqs * time_shift - 1j * phase_shift)
    return np.fft.ifft(spectrum)[:n]


def aligned_lower(main, lower, mode=(2, 2), window=(-90.0, -40.0)):
    """`lower`'s `mode` on `main`'s times, shifted in time and rotated by a constant phase to best match `main` (least
    squares) over `window` (t / M_f from the strain peak; the stored superrest data start at about -95 M_f). Returns
    (h_lower, dt, phi). Used for the Lev5 - Lev4 numerical error: a constant time and phase offset between resolutions is
    not an error for fits with free complex amplitudes."""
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
