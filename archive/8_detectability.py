"""Outlook for detector data: how loud must a ringdown be for the extra term to matter?

(2,2) strain with white noise (a flat PSD; a first-order stand-in for a detector). At ringdown SNR rho (the SNR of the
(2,2) signal from t0 on), adding a term raises the log likelihood by Delta chi^2 = rho^2 * f, where f is the fraction
of the signal's power it explains beyond the QNMs. f is computed for the light-ring term (fixed frequency) and for a
free frequency (best over the grid), for each QNM content; rho_req = sqrt(DCHI2 / f) is the SNR at which it gives
Delta chi^2 = DCHI2. Writes results/8_detectability.pkl.
"""

import sys

import numpy as np

import core

T0S = [0.0, 5.0, 10.0]
T = 40.0
DCHI2 = 11.8          # 3 sigma for the two real amplitude parameters
EXTRA = [(2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]
CONTENTS = {f"n{N}": [(2, 2, n, 1) for n in range(N + 1)] + EXTRA for N in (1, 2, 3, 4, 6)}
GRID = core.frequency_grid(re=(0.1, 1.3), im=(0.01, 1.2), n=(61, 60))[0]

if __name__ == "__main__":
    worker, n_workers = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    rows = []
    for sim in core.aligned_ids()[worker::n_workers]:
        try:
            wf = core.load(sim, "strain")
        except Exception as err:
            print(sim, "failed", err, flush=True)
            continue
        Mf, chif = wf.Mf, wf.chif
        lr = core.dw_lr(chif)
        for t0 in T0S:
            for name, modes in CONTENTS.items():
                term = core.ExtraTerm(wf, modes, t0 * Mf, T * Mf, 1.0, prior_scale=1e4)   # ~ profile chi^2 (scale-free)
                power = term.window.factor * float(np.sum(np.abs(np.asarray(term.window.data)) ** 2))
                f_lr = term(np.array([[lr.real, -lr.imag]]))["dchi2"][0] / power
                f_free = term(GRID)["dchi2"].max() / power
                rows.append(dict(sim=sim, chif=chif, t0=t0, content=name, f_lr=f_lr, f_free=f_free,
                                 f_qnm_residual=term.chi2_qnm / power))
        print(sim, flush=True)
    core.save(rows, f"8_detectability_{worker}.pkl")
