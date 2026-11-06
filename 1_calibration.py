"""Calibrate the Gaussian direct wave's (GDW's) three constants (A, B, C) jointly by least squares on NR (2,2) data.

For each trial (A, B, C), every run and start time is fitted by unweighted linear least squares (QNMs plus the GDW,
all amplitudes free), and the mean log fraction of the data left in the residual is minimised. Run with the argument
`strain` or `news` (default).
"""

import sys

import bayrnr
import numpy as np
from scipy.optimize import minimize

from core import load_cce

KIND = sys.argv[1] if len(sys.argv) > 1 else "news"
RUNS = ["SXS:BBH_ExtCCE:0001", "SXS:BBH_ExtCCE:0004", "SXS:BBH_ExtCCE:0010", "SXS:BBH:0186", "SXS:BBH:0201",
        "SXS:BBH:0293", "SXS:BBH:2156", "SXS:BBH:2160", "SXS:BBH:2208", "SXS:BBH:2480", "SXS:BBH:2483", "SXS:BBH:2486"]
T0S = [-5.0, 0.0, 5.0]   # window starts, M_f from the strain peak
T = 15.0                 # window length, M_f
QNMS = [(2, 2, 0, 1), (2, 2, 1, 1), (2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]   # (l, m, n, p); p = -1 is the mirror
START = [0.91, 1.19, 0.008]                                                       # archive/dw_term.py


def residual_fraction(s, y, omegas, s0, gdw=None):
    """|y - fit|^2 / |y|^2 over [s0, s0 + T), with an optional GDW column of constants `gdw` = (A, B, C)."""
    w = (s >= s0) & (s < s0 + T)
    s, y = s[w], y[w]
    X = np.exp(-1j * np.outer(s - s0, omegas))
    if gdw is not None:
        A, B, C = gdw
        w_p = A * omegas[0].real + 1j * B * omegas[0].imag
        X = np.column_stack([X, np.exp(-1j * w_p * (s - s0) - 0.5 * C * (s**2 - s0**2))])
    amps = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.sum(np.abs(y - X @ amps) ** 2) / np.sum(np.abs(y) ** 2)


data = []
for run in RUNS:
    wf = load_cce(run.split(":")[-1], KIND) if "ExtCCE" in run else bayrnr.load_sxs(run, kind=KIND, download=False)
    data.append((wf.times / wf.Mf, wf[(2, 2)], np.array([bayrnr.kerr.omega(*q, wf.chif) for q in QNMS])))   # M_f units


def cost(gdw):
    return np.mean([np.log(residual_fraction(s, y, om, s0, gdw)) for s, y, om in data for s0 in T0S])


best = minimize(cost, START, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12))
print(f"{KIND}: geometric mean residual fraction")
print(f"QNMs only    : {np.exp(cost(None)):.3e}")
print(f"archive      : {np.exp(cost(START)):.3e}  (A, B, C) = {START}")
print(f"recalibrated : {np.exp(best.fun):.3e}  (A, B, C) = ({best.x[0]:.3f}, {best.x[1]:.3f}, {best.x[2]:.4f})")
for (s, y, om), run in zip(data, RUNS):
    print(run, " ".join(f"{residual_fraction(s, y, om, s0):.1e}->{residual_fraction(s, y, om, s0, best.x):.1e}"
                        for s0 in T0S))
