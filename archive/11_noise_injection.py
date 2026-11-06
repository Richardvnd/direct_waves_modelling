"""Does the tied Gaussian direct-wave term help in LIGO-like noise when only (2,2,0) and maybe (2,2,1) are fitted?

Injection: the SXS:BBH:0305 (2,2) strain, face-on, one detector with F+ = 1 (data = Re h22), scaled to a remnant of
MF_DET solar masses (detector frame) and sampled at FS. Noise: Gaussian, coloured by the analytic aLIGO design PSD
(Ajith 2011, zero-detuned high power), with S(f < F_LOW) held at S(F_LOW). The amplitude is set by the optimal SNR of
the signal over [t_peak, t_peak + T]; earlier windows then contain more SNR, as in real data.

Model: (2,2,n <= N) (and optionally the dw_term column, frequency and timescale from the trial remnant), each complex
amplitude as two real coefficients with a N(0, s^2) prior, s = AMP_PRIOR x the peak strain, marginalised
analytically. Flat prior on (M_f, chi_f) on a grid. Since the design matrix does not depend on the noise, the whitened
bases are built once per (t0, model) and every realisation only needs one projection.

Usage: 11_noise_injection.py SNR. Writes results/11_noise_injection_snr<SNR>.pkl.
"""

import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, solve_triangular, toeplitz
from scipy.special import logsumexp

import core
import dw_term

SIM = "SXS:BBH:0305"
SNR = float(sys.argv[1])
MF_DET = 68.0                      # detector-frame remnant mass (solar masses)
T_SUN = 4.925490947641267e-06      # G M_sun / c^3 (s)
FS = 4096.0
F_LOW = 20.0
T = 60.0                           # window length (M_f)
T0S = [-10.0, -5.0, 0.0, 5.0, 10.0]
MODELS = {"N0": (0, False), "N1": (1, False), "N0+DW": (0, True), "N1+DW": (1, True)}
N_REAL = 200
AMP_PRIOR = 5.0
GRID_M = np.linspace(-0.4, 0.4, 81)        # relative mass offset
GRID_CHI = np.linspace(0.0, 0.98, 50)
SEED = 20261031


def psd_aligo(f):
    x = np.maximum(f, F_LOW) / 215.0
    return 1e-49 * (x**-4.14 - 5 * x**-2 + 111 * (1 - x**2 + 0.5 * x**4) / (1 + 0.5 * x**2))


def acf(n):
    """Autocovariance of the noise at lags 0..n-1 samples (one-sided PSD)."""
    nfft = 2**18
    f = np.fft.rfftfreq(nfft, 1 / FS)
    rho = np.fft.irfft(psd_aligo(f), n=nfft) * FS / 2
    return rho[:n]


# Injection on the sample grid, t in M_f from the strain peak.
wf = core.load(SIM, kind="strain")
Mf_sim, chif = wf.Mf, wf.chif
t_sim, h_sim = np.asarray(wf.times) / Mf_sim, np.asarray(wf[(2, 2)])
Mf_s = MF_DET * T_SUN                                   # 1 M_f in seconds
dt = 1 / FS / Mf_s                                      # sample spacing in M_f
n_win = int(round(T / dt))
L = np.linalg.cholesky(toeplitz(acf(n_win)))           # per-window noise covariance (same for every t0)
signal = CubicSpline(t_sim, h_sim.real)

CHI = np.linspace(0.0, 0.99, 400)
splines = [(CubicSpline(CHI, w.real), CubicSpline(CHI, w.imag))
           for w in np.array([[core.kerr((2, 2, n, 1), c) for c in CHI] for n in range(2)])]


def omegas(c, N):
    return np.array([splines[n][0](c) + 1j * splines[n][1](c) for n in range(N + 1)])


def columns(s, s0, M, c, N, dw):
    """Real design matrix on times s (true-M_f units from the peak) for trial remnant M (true-M_f units), spin c."""
    w = omegas(c, N)
    E = np.exp(-1j * np.outer(s - s0, w) / M)
    if dw:
        E = np.hstack([E, dw_term.column(s, s0, w[0], M)[:, None]])
    return np.hstack([E.real, E.imag])


# Scale: optimal SNR over [0, T] equals SNR.
s_post = np.arange(n_win) * dt
x_post = solve_triangular(L, signal(s_post), lower=True)
scale = SNR / np.linalg.norm(x_post)
peak = np.abs(h_sim).max() * scale
rng = np.random.default_rng(SEED + int(SNR))

out = dict(sim=SIM, snr=SNR, chif=chif, grid_M=GRID_M, grid_chi=GRID_CHI, t0=T0S, models=list(MODELS), rows={})
for t0 in T0S:
    s = t0 + np.arange(n_win) * dt
    h = scale * signal(s)
    hw = solve_triangular(L, h, lower=True)
    noise_w = rng.standard_normal((N_REAL, n_win))       # whitened noise: L^{-1} n ~ N(0, I)
    data_w = np.vstack([hw, hw + noise_w])               # row 0: zero noise
    for name, (N, dw) in MODELS.items():
        logZ = np.zeros((len(data_w), len(GRID_M), len(GRID_CHI)))
        for i, a in enumerate(GRID_M):
            for j, c in enumerate(GRID_CHI):
                Bw = solve_triangular(L, columns(s, t0, 1 + a, c, N, dw), lower=True)
                G = Bw.T @ Bw
                A = G + np.eye(len(G)) / (AMP_PRIOR * peak) ** 2
                cf = cho_factor(A)
                b = data_w @ Bw                              # (R, k)
                quad = np.einsum("rk,rk->r", b, cho_solve(cf, b.T).T)
                logdet = 2 * np.log(np.diag(cf[0])).sum() + len(G) * np.log((AMP_PRIOR * peak) ** 2)
                logZ[:, i, j] = 0.5 * quad - 0.5 * logdet
        # Summaries per realisation: posterior means/sds, truth inside the 90% HPD region, evidence.
        post = np.exp(logZ - logZ.max(axis=(1, 2), keepdims=True))
        post /= post.sum(axis=(1, 2), keepdims=True)
        pM, pC = post.sum(axis=2), post.sum(axis=1)
        mM, mC = pM @ GRID_M, pC @ GRID_CHI
        sM = np.sqrt(pM @ GRID_M**2 - mM**2)
        sC = np.sqrt(pC @ GRID_CHI**2 - mC**2)
        it, jt = np.argmin(abs(GRID_M)), np.argmin(abs(GRID_CHI - chif))
        flat = post.reshape(len(post), -1)
        order = np.argsort(-flat, axis=1)
        cum = np.cumsum(np.take_along_axis(flat, order, axis=1), axis=1)
        rank = np.argsort(order, axis=1)[:, it * len(GRID_CHI) + jt]
        covered = cum[np.arange(len(flat)), rank] - flat[:, it * len(GRID_CHI) + jt] < 0.9
        imax = np.unravel_index(np.argmax(flat, axis=1), post.shape[1:])
        out["rows"][(t0, name)] = dict(mean_dM=mM, mean_chi=mC, sd_dM=sM, sd_chi=sC, covered=covered,
                                       map_dM=GRID_M[imax[0]], map_chi=GRID_CHI[imax[1]],
                                       logZ=logsumexp(logZ, axis=(1, 2)), pM=pM[:1], pC=pC[:1])
        r = out["rows"][(t0, name)]
        print(f"SNR {SNR:g} t0 {t0:+g} {name:6}: zero-noise mean dM={r['mean_dM'][0]:+.3f} "
              f"chi-chif={r['mean_chi'][0] - chif:+.3f} | sd {np.median(sM[1:]):.3f} {np.median(sC[1:]):.3f} | "
              f"coverage {covered[1:].mean():.2f}", flush=True)
core.save(out, f"11_noise_injection_snr{SNR:g}.pkl")
