"""Shared tools: data and noise, Kerr / light-ring reference frequencies, the grid likelihood of an extra (non-QNM) term,
and the rational filter.

Units: frequencies are in units of the remnant mass (M_f omega); waveform times are in the simulation's units (total
mass M), so a frequency x enters the model as exp(-i x t / M_f).

The central object is `extra_term_grid`. The model is

    d = sum_k C_k QNM_k(t) + A f(theta; t) + noise,

with the QNMs at their Kerr frequencies and an extra term f of nonlinear parameters theta (e.g. a damped sinusoid of
free complex frequency). For fixed theta the model is linear, so every amplitude (C_k and A) is marginalised
analytically and the posterior of theta is evaluated on a grid instead of with MCMC. With everything whitened, let u be
the extra term's two real columns (f and i f) with the QNM columns projected out, and r the QNM-only residual:

    S(theta) = u^T u,     c(theta) = u^T r,
    amplitude: a = (S + I/s^2)^-1 c                     (posterior mode for a Gaussian prior A ~ N(0, s^2), A at t0)
    Delta chi^2(theta) = 2 a^T c - a^T S a               (chi^2 drop at that amplitude; c^T S^-1 c as s -> infinity)
    Delta log L(theta) = 1/2 c^T (S + I/s^2)^-1 c - 1/2 log det(I + s^2 S)   (evidence ratio against QNMs only)

As s -> infinity, Delta chi^2 is the |b|^2 of BayRNR's significance for the extra term given the QNMs. A flat amplitude
prior would make the evidence diverge wherever f is (nearly) a combination of the fixed QNMs, so a proper prior is
needed; s is the largest |data| over the window (ExtraTerm's prior_scale = 1).
"""

import json
import os
import pickle
import warnings
from functools import cache

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import jax
import jax.numpy as jnp
import numpy as np
import qnm

import bayrnr
from bayrnr.fits.nonlinear import _prepare_linear
from bayrnr.fits._common import resolve_inputs
from bayrnr.modes import parse_modes

jax.config.update("jax_enable_x64", True)
warnings.filterwarnings("ignore", message=".*metadata.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
CCE_ROOT = os.environ.get("CCE_ROOT", "/data/rvnd2-2/CCE_data/superrest_data")   # superrest pickles (cluster default)
SIM_FILE = os.path.join(ROOT, "simulations.txt")


# ── Simulations ────────────────────────────────────────────────────────────

def read_sims(types=None, batches=None):
    """Rows of simulations.txt (from direct_waves_LR, App. A of arXiv:2610.25176) as dicts."""
    rows = []
    for line in open(SIM_FILE):
        if line.startswith("#") or not line.strip():
            continue
        sim_id, q, q_bin, typ, batch, bayes = line.split()
        if (types is None or typ in types) and (batches is None or batch in batches):
            rows.append(dict(id=sim_id, q=float(q), q_bin=q_bin, type=typ, batch=batch, bayes=bayes == "bayes"))
    return rows


def aligned_ids():
    """Every aligned, quasicircular run of the list (the set the paper's light-ring line is fitted to)."""
    return [r["id"] for r in read_sims(types=["aligned"])]


# ── Data ───────────────────────────────────────────────────────────────────

def _cce_raw(number, kind, lev):
    stem = f"{CCE_ROOT}/SXS:BBH_ExtCCE_superrest:{number}/SXS:BBH_ExtCCE_superrest:{number}_{lev}_R2"
    suffix = {"strain": "h", "news": "news", "psi4": "psi4"}[kind]
    d = pickle.load(open(f"{stem}_{suffix}.pickle", "rb"))
    meta = json.load(open(f"{stem}_metadata.json"))
    t = np.asarray(d.pop("times"), float)
    return t, {k: np.asarray(v) for k, v in d.items()}, float(meta["M_f"]), float(np.linalg.norm(meta["chi_f"]))


@cache
def load(sim_id, kind="news", level=None):
    """bayrnr.Waveform of a run, t = 0 at the peak of the (2,2) strain, with Mf and chif.

    "SXS:BBH_ExtCCE:00xx" reads the superrest-frame CCE pickles (Lev5 by default); "SXS:BBH:xxxx" goes through
    bayrnr.load_sxs (highest resolution unless `level` is given). Only runs whose remnant spin is along +z are
    handled (the aligned runs), so (l, m) are the remnant-frame modes.
    """
    if "ExtCCE" in sim_id:
        number = sim_id.split(":")[-1]
        lev = f"Lev{level or 5}"
        t, d, Mf, chif = _cce_raw(number, kind, lev)
        th, dh, *_ = _cce_raw(number, "strain", lev)
        t_peak = th[np.argmax(np.abs(dh[(2, 2)]))]
        return bayrnr.Waveform(t - t_peak, d, Mf=Mf, chif=chif, kind=kind, metadata={"simulation": sim_id})
    name = sim_id if level is None else f"{sim_id}/Lev{level}"
    wf = bayrnr.load_sxs(name, kind=kind, download=False)
    return wf


def levels(sim_id):
    import sxs

    return sorted(sxs.load("simulations", download=False)[sim_id]["lev_numbers"])


ALIGN_WINDOW = (-100.0, 0.0)     # pre-merger stretch (M) the two resolutions are aligned over


def aligned_residual(hi, lo, t_end, t_start=-10.0, dt=0.1):
    """hi - lo after aligning lo in time and phase (a rotation about z: e^{i m dphi}) over ALIGN_WINDOW.

    BayRNR's get_residuals aligns in time only. That suffices for superrest-frame CCE data, but the extrapolated SXS
    levels can differ by a constant phase, which then dominates the residual (cf. direct_waves_LR/core.py).
    """
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize

    grid = np.arange(*ALIGN_WINDOW, dt)
    hi22 = CubicSpline(hi.times, hi[(2, 2)])(grid)
    lo22 = CubicSpline(lo.times, lo[(2, 2)])
    cost = lambda p: np.sum(np.abs(hi22 - np.exp(2j * p[1]) * lo22(grid + p[0])) ** 2)
    dt_, dphi = minimize(cost, [0.0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-18)).x
    times = np.arange(t_start, t_end, dt)
    modes = [lm for lm in hi.spherical_modes if lm in lo]
    res = {lm: CubicSpline(hi.times, hi[lm])(times) - np.exp(1j * lm[1] * dphi) * CubicSpline(lo.times, lo[lm])(times + dt_)
           for lm in modes}
    return bayrnr.Waveform(times, res, Mf=hi.Mf, chif=hi.chif, kind=hi.kind,
                           metadata={"align_dt": float(dt_), "align_dphi": float(dphi)})


@cache
def noise(sim_id, kind="news", kernel="GP"):
    """GP noise model from the two highest resolutions (BayRNR's pooled hyperparameters, amplitude from the residual).

    CCE runs use their pretrained models (trained on the same superrest data). Extrapolated SXS runs use the residual of
    `aligned_residual`.
    """
    if "ExtCCE" in sim_id:
        return bayrnr.GPNoise.pretrained(sim_id.split(":")[-1], kind=kind, kernel=kernel)
    lo_lev, hi_lev = levels(sim_id)[-2:]
    hi, lo = load(sim_id, kind, hi_lev), load(sim_id, kind, lo_lev)
    t_end = min(hi.times[-1], lo.times[-1], 300.0) - 1.0
    residual = aligned_residual(hi, lo, t_end)
    return bayrnr.GPNoise.from_residual(residual, hi.Mf, hi.chif, kind=kind, kernel=kernel,
                                        floor_window=(min(250.0, t_end - 40.0), np.inf))


# ── Reference frequencies (M_f omega) ──────────────────────────────────────

def kerr(mode, chif):
    """Kerr QNM (l, m, n, p) in M_f units; p = -1 is the mirror -conj(omega_{l,-m,n})."""
    l, m, n, p = mode
    omega = complex(qnm.modes_cache(s=-2, l=l, m=p * m, n=n)(a=chif)[0])
    return omega if p == 1 else -np.conj(omega)


def light_ring(chif, m=2):
    """m Omega_LR - i lambda of the prograde equatorial photon orbit."""
    r_ph = 2 * (1 + np.cos((2 / 3) * np.arccos(-chif)))
    b_ph = (-2 * chif + r_ph * np.sqrt(chif**2 + r_ph**2 - 2 * r_ph)) / (r_ph - 2)
    delta = r_ph**2 - 2 * r_ph + chif**2
    rpp = 2 * chif**2 - 2 * b_ph**2 + 12 * r_ph**2
    dtdsigma = (chif**2 * r_ph + 2 * chif**2 - 2 * chif * b_ph + r_ph**3) / (r_ph * delta)
    return m / (r_ph**1.5 + chif) - 1j * np.sqrt(rpp / (2 * r_ph**4)) / dtdsigma


def horizon(chif, m=2):
    """m Omega_H - i kappa."""
    r_plus = 1 + np.sqrt(1 - chif**2)
    return m * chif / (2 * r_plus) - 1j * np.sqrt(1 - chif**2) / (2 * r_plus)


DW_A, DW_B = 0.7283, 0.6842          # arXiv:2610.25176: Re = 0.73 m Omega_LR, -Im = 0.68 lambda


def dw_lr(chif, m=2):
    lr = light_ring(chif, m)
    return DW_A * lr.real + 1j * DW_B * lr.imag


# ── Extra terms f(theta; t), t measured from t0, theta in M_f units ───────

def damped(theta, t, Mf, t0=None):
    """exp(-i w t) with w = theta[0] - i theta[1] (theta[1] = -Im w > 0); amplitude at t0."""
    w = (theta[:, 0] - 1j * theta[:, 1]) / Mf
    return jnp.exp(-1j * w[:, None] * t[None, :])


def damped_t0(theta, t, Mf, t0):
    return damped(theta, t, Mf)


def chirped(theta, t, Mf, t0):
    """Linearly evolving complex frequency w(s) = w_p + wdot s (s in M_f from the strain peak), amplitude at t0:
    exp(-i int_{t0}^{t} w(s) ds) = exp(-i w_p (t - t0) - i wdot (t^2 - t0^2) / 2).

    theta = (Re w_p, -Im w_p, Re wdot, -Im wdot) in M_f units; w_p is the frequency at the peak. If the extra term
    really is one such component, (w_p, wdot) do not depend on t0 (the "straight lines" of arXiv:2610.25176 Fig. 2).
    """
    wp = theta[:, 0] - 1j * theta[:, 1]
    wdot = theta[:, 2] - 1j * theta[:, 3]
    s0 = t0 / Mf
    s = (t + t0) / Mf
    return jnp.exp(-1j * wp[:, None] * (s - s0)[None, :] - 0.5j * wdot[:, None] * (s**2 - s0**2)[None, :])


# ── Grid likelihood ────────────────────────────────────────────────────────

def linear_part(wf, modes, t0, T, K, spherical_modes=((2, 2),)):
    inputs = resolve_inputs(wf, None, None, None, None, [tuple(lm) for lm in spherical_modes])
    terms, lin, _ = _prepare_linear(inputs, parse_modes(list(modes)), t0, T, K, False, False, "closest", None)
    return inputs, lin


def _real(x, factor):
    """Complex (S, N, ...) -> real (2 S N, ...) with the inner product factor Re(x^H y) built in."""
    x = jnp.reshape(x, (x.shape[0] * x.shape[1],) + x.shape[2:])         # explicit: (-1, 0) fails with no QNMs
    return jnp.sqrt(factor) * jnp.concatenate([jnp.real(x), jnp.imag(x)], axis=0)


@jax.jit
def _project(Q, r, u, prior_var):
    """Delta chi^2, Gaussian-prior evidence ratio and amplitude for real extra columns u (D, n, 2).

    Q (D, r) is an orthonormal basis of the QNM columns and `r` the QNM-only residual (already orthogonal to Q), so
    the part of the extra term the QNMs cannot absorb is u - Q Q^T u. Working with that projection, rather than with
    the inverse of the QNM Fisher matrix, stays accurate when the QNM columns are nearly degenerate (many overtones).
    """
    up = u - jnp.einsum("dr,rkj->dkj", Q, jnp.einsum("dr,dkj->rkj", Q, u))
    S = jnp.einsum("dki,dkj->kij", up, up)                                    # (n, 2, 2)
    c = jnp.einsum("dkj,d->kj", up, r)                                        # (n, 2)
    lam, V = jnp.linalg.eigh(S)
    lam = jnp.maximum(lam, 0.0)                                               # rounding can leave tiny negatives
    cv = jnp.einsum("kij,ki->kj", V, c)
    # Gaussian prior A ~ N(0, prior_var I). The amplitude is its posterior mode (a ridge solution), and Delta chi^2 is
    # the chi^2 drop at that amplitude, so an extra term (nearly) inside the QNM span cannot buy a large drop with a
    # huge, cancelling amplitude. dlogL is the log evidence ratio against the QNM-only model.
    a = cv / (lam + 1.0 / prior_var)
    dchi2 = jnp.sum(2 * a * cv - a**2 * lam, axis=1)
    A = jnp.einsum("kij,kj->ki", V, a)
    dlogL = 0.5 * jnp.sum(cv * a, axis=1) - 0.5 * jnp.sum(jnp.log1p(prior_var * lam), axis=1)
    return dchi2, dlogL, A[:, 0] + 1j * A[:, 1]


class ExtraTerm:
    """The QNM fit on one window, prepared once; `__call__(thetas)` adds A f(theta) for each row of `thetas`.

    `modes` are the fixed-frequency QNMs; the extra term enters spherical mode `target` (or every fitted spherical mode
    with the weights `mixing`, a dict {(l, m): coefficient}). `term(theta, t, Mf, t0)` gets the window's times measured
    from t0 (simulation units) and the absolute start time t0. `fixed(t, Mf, t0)` optionally returns further columns
    (a list of (N,) complex arrays on the same times, in the same spherical modes as the extra term) that join the QNMs
    as fixed-shape terms with free (flat-prior, marginalised) amplitudes, e.g. a tied direct-wave term.
    """

    def __init__(self, wf, modes, t0, T, K, term=damped, spherical_modes=((2, 2),), target=(2, 2), mixing=None,
                 prior_scale=1.0, fixed=None):
        inputs, lin = linear_part(wf, modes, t0, T, K, spherical_modes)
        self.inputs, self.lin, self.window, self.term, self.t0 = inputs, lin, lin.window, term, t0
        self.weights = np.array([(mixing or {target: 1.0}).get(tuple(lm), 0.0) for lm in inputs.spherical_modes],
                                complex)
        factor = self.window.factor
        G = np.asarray(_real(lin.WM, factor))                     # (D, Q)
        if fixed is not None:
            for f in fixed(np.asarray(self.window.t), inputs.Mf, t0):
                wu = self.window.whiten(self.weights[:, None, None] * jnp.asarray(f)[None, :, None])[..., 0]
                G = np.column_stack([G, np.asarray(_real(jnp.stack([wu, 1j * wu], axis=-1), factor))])
        wr = np.asarray(_real(lin.wr, factor))
        if G.shape[1]:
            U, s, _ = np.linalg.svd(G, full_matrices=False)
            Q = U[:, s > 1e-13 * s[0]]
        else:
            Q = np.zeros((len(wr), 0))
        self.Q = jnp.asarray(Q)
        self.r = jnp.asarray(wr - Q @ (Q.T @ wr))
        self.chi2_qnm = float(np.sum(np.asarray(self.r) ** 2))
        self.n_data = int(len(wr))
        # Amplitude prior: Gaussian, standard deviation prior_scale x the largest |data| in the target over the window.
        target_index = int(np.argmax(np.abs(self.weights)))
        self.prior_var = float((prior_scale * np.max(np.abs(np.asarray(self.window.data)[target_index]))) ** 2)

    def __call__(self, thetas, chunk=1024):
        thetas = np.atleast_2d(np.asarray(thetas, float))
        out_d, out_l, out_a = [], [], []
        for i in range(0, len(thetas), chunk):
            f = self.term(jnp.asarray(thetas[i:i + chunk]), self.window.t, self.inputs.Mf, self.t0)   # (n, N)
            E = self.weights[:, None, None] * jnp.transpose(f)[None]                                 # (S, N, n)
            wu = self.window.whiten(E)
            u = _real(jnp.stack([wu, 1j * wu], axis=-1), self.window.factor)                       # (D, n, 2)
            d, l, a = _project(self.Q, self.r, u, self.prior_var)
            out_d.append(np.asarray(d)); out_l.append(np.asarray(l)); out_a.append(np.asarray(a))
        return dict(dchi2=np.concatenate(out_d), dlogL=np.concatenate(out_l), amplitude=np.concatenate(out_a),
                    chi2_qnm=self.chi2_qnm, n_data=self.n_data, Mf=self.inputs.Mf, chif=self.inputs.chif,
                    prior_sd=float(np.sqrt(self.prior_var)))


def extra_term_grid(wf, modes, t0, T, K, thetas, term=None, **kwargs):
    """Delta chi^2, Delta log L and amplitude (Gaussian amplitude prior) of adding A f(theta) to the fit, per theta."""
    return ExtraTerm(wf, modes, t0, T, K, term=term or damped_t0, **kwargs)(thetas)


def frequency_grid(re=(0.2, 1.2), im=(0.0, 0.8), n=(201, 161)):
    """(thetas, Re axis, -Im axis) for a damped term."""
    x = np.linspace(*re, n[0])
    y = np.linspace(*im, n[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()]), x, y


def posterior(dlogL, shape):
    p = np.exp(dlogL - np.max(dlogL)).reshape(shape)
    return p / p.sum()


# ── Plain least squares on one spherical mode (frequencies in M_f units) ──

def window(t, y, t0, T):
    w = (t >= t0 - 1e-9) & (t < t0 + T - 1e-9)
    return t[w], y[w]


def ls_fit(t, y, omegas, t0, T, Mf, weights=None):
    """Amplitudes (at t0) of exp(-i w (t - t0) / Mf) for each w in `omegas` over [t0, t0 + T), and the mismatch."""
    tw, yw = window(t, y, t0, T)
    B = np.exp(-1j * np.outer(tw - t0, np.asarray(omegas)) / Mf)
    C = np.linalg.lstsq(B, yw, rcond=None)[0]
    model = B @ C
    mm = 1 - np.abs(np.vdot(model, yw)) / np.sqrt(np.vdot(model, model).real * np.vdot(yw, yw).real)
    return C, float(mm)


def evaluate(t, C, omegas, t0, Mf):
    return np.exp(-1j * np.outer(t - t0, np.asarray(omegas)) / Mf) @ C


def mode_omegas(modes, chif):
    return [kerr(m, chif) for m in modes]


# ── Filtering (direct_waves_LR/core.py) ────────────────────────────────────

def rational_filter(t, y, omegas, t_taper=100.0, pad_factor=2, compensate=True):
    """`y` with each complex frequency in `omegas` (data units) removed (Ma et al. arXiv:2207.10870)."""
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


def instantaneous_frequency(t, z):
    """i zdot / z (e^{-i omega t} convention)."""
    return 1j * np.gradient(z, t) / z


def save(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "wb") as f:
        pickle.dump(obj, f)


def read(name):
    with open(os.path.join(RESULTS, name), "rb") as f:
        return pickle.load(f)
