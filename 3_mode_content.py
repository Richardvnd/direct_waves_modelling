"""Fig. 1 of arXiv:2510.13954 (QNM content of CCE:0010 against start time) with BayRNR, with the horizon
(original DW), light-ring (LRDW) and Gaussian (GDWnews) direct waves added to the (2,2) candidates. Settings as bgp_qnm_content/0_get_qnm_model_fast.py.
Pass --prune to prune the selected models (figures get a _prune suffix).
"""

import sys
from multiprocessing import Pool

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import horizon, load_cce, lrdw

PRUNE = "--prune" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--prune"]
T0S = np.arange(0.0, 60.1, 1.0) if not ARGS else np.array(ARGS, float)
SUFFIX = "_prune" if PRUNE else ""
T, THRESHOLD, N_MAX = 100.0, 0.9999, 6
SPH = [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (7, 6)]
NONLINEAR = [(2, 2, 0, 1, 2, 2, 0, 1), (2, 2, 0, 1, 3, 3, 0, 1), (3, 3, 0, 1, 3, 3, 0, 1), (2, 2, 0, 1, 4, 4, 0, 1),
             (2, 2, 0, 1) * 3]


wf = load_cce("0010")
K = bayrnr.GPNoise.pretrained("0010", kind="news")

w_lr = lrdw(wf.chif) / wf.Mf     # custom frequencies are in data units
w_h = horizon(wf.chif) / wf.Mf
INITIAL = [(*lm, 0, 1) for lm in SPH]
CANDIDATES = ([(*lm, n, 1) for lm in SPH for n in range(1, N_MAX + 1)]
              + [(*lm, n, -1) for lm in SPH for n in range(N_MAX + 1)]
              + SPH + NONLINEAR + [(2, 2, w_h.real, w_h.imag), (2, 2, w_lr.real, w_lr.imag), (2, 2, "GDWnews")])


def select(t0):
    res = bayrnr.select(wf, CANDIDATES, t0, T, modes=INITIAL, K=K, spherical_modes=SPH, threshold=THRESHOLD,
                        candidate_type="prograde_sequential", n_max=N_MAX, prune=PRUNE, progress_bar=False)
    print(f"t0 = {t0:g}: {[str(bayrnr.parse_mode(m)) for m in res.modes if m not in INITIAL]}", flush=True)
    return res


if __name__ == "__main__":
    with Pool(min(len(T0S), 16)) as pool:
        content = bayrnr.ModeContent(pool.map(select, T0S))
    print(content.table())
    ax = content.plot(groups=[lm for lm in SPH if lm[0] == lm[1]])   # show the l = m harmonics only
    ax.figure.savefig(f"figs/3_mode_content{SUFFIX}.png", dpi=300, bbox_inches="tight")
    # (2,2) QNMs, LRDW and GDW: |C| referred to the peak (t = 0), median and 90% band, where selected
    _, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_prop_cycle(color=plt.cm.tab20.colors)   # more modes than the default 10 colours
    content.plot_amplitudes([m for m in content.modes if bayrnr.parse_mode(m).ell_m == (2, 2)], t_ref=0.0, ax=ax)
    ax.figure.savefig(f"figs/3_amplitudes_22{SUFFIX}.png", dpi=300, bbox_inches="tight")
