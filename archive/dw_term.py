"""The tied Gaussian direct-wave term as a single linear column, fixed by the remnant (M_f, chi_f).

    h_DW(s) = A exp[-i w_p (s - s0) - GDOT (s^2 - s0^2) / 2],    s = (t - t_peak) / M_f,

normalised to 1 at the window start s0 (like a QNM column), with

    w_p = 0.91 Re w_220 - 1.19 i gamma_220       (gamma_220 = -Im w_220; 1.19 gamma_220 = 0.55 lambda to 4% for
    GDOT = 0.008                                  chi_f <= 0.95)

so the only free parameter is the complex amplitude A. Written in terms of the (2,2,0) mode so that any code that
already has w_220 can build it. NumPy only; swap np for jnp to use it inside JAX/numpyro.
"""

import numpy as np

A_RE, A_IM, GDOT = 0.91, 1.19, 0.008


def omega_p(omega_220):
    """Complex frequency of the term at the strain peak, from the (2,2,0) QNM (any units)."""
    return A_RE * np.real(omega_220) + 1j * A_IM * np.imag(omega_220)


def column(t, t0, omega_220, Mf, t_peak=0.0):
    """The term on times `t` (same units as Mf, t0 and t_peak), equal to 1 at t = t0; omega_220 in 1/M_f units."""
    s, s0 = (np.asarray(t) - t_peak) / Mf, (t0 - t_peak) / Mf
    return np.exp(-1j * omega_p(omega_220) * (s - s0) - 0.5 * GDOT * (s**2 - s0**2))


def real_quadratures(t, t0, f_220, g_220, Mf_seconds, t_peak):
    """Envelope-times-cos and envelope-times-sin columns for real detector data (SI units, as in `ringdown`).

    f_220 in Hz and g_220 = 1/tau_220 in 1/s, Mf_seconds = G M_f / c^3 (detector frame), times in s. The term is
    env(t) [x cos(2 pi f t) + y sin(2 pi f t)] with t measured from t0, like ringdown's damped sinusoids.
    """
    tau, tau0 = np.asarray(t) - t_peak, t0 - t_peak
    env = np.exp(-A_IM * g_220 * (tau - tau0) - 0.5 * GDOT / Mf_seconds**2 * (tau**2 - tau0**2))
    phase = 2 * np.pi * A_RE * f_220 * (np.asarray(t) - t0)
    return env * np.cos(phase), env * np.sin(phase)
