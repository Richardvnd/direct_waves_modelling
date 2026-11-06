"""NR prediction for the 221 under the DW in GW250114: A_221 / A_220 at the peak in SXS:BBH:0305 (q = 1.2, chi_f = 0.69).

Least-squares fits of the (2,2) strain over T = 100 M_f from each t0, with 220 + 221 and with 220 + 221 + tied DW
(19_recalibrate_recovery.column, constants 19_recalibrate_recovery.TIED), each QNM amplitude extrapolated to the peak.
Compare with the 90% upper limits of fast_grid_amplitudes.py 220+221 on the event.

    nr_overtone_ratio.py
"""

import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

r19 = importlib.import_module("19_recalibrate_recovery")
T0S = (-20, -15, -10, -5, 0, 5, 10)

if __name__ == "__main__":
    wf = core.load("SXS:BBH:0305", kind="strain")
    t, y, Mf, chif = np.asarray(wf.times), np.asarray(wf[(2, 2)]), wf.Mf, wf.chif
    t = t - t[np.argmax(abs(y))]
    w = np.array([r19.kerr(n, chif) for n in range(2)])
    print(" t0   A221/A220 at peak: 220+221   220+221+DW")
    for t0 in T0S:
        out = []
        for dw in (False, True):
            tw, yw = core.window(t, y, t0 * Mf, 100 * Mf)
            B = np.exp(-1j * np.outer(tw - t0 * Mf, w) / Mf)
            if dw:
                B = np.column_stack([B, r19.column(r19.TIED, tw, t0 * Mf, Mf, chif)])
            C = np.linalg.lstsq(B, yw, rcond=None)[0][:2] * np.exp(1j * w * t0)
            out.append(abs(C[1] / C[0]))
        print(f"{t0:+4d}   {out[0]:24.2f}   {out[1]:10.2f}")
