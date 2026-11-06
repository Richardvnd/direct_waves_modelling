"""Fixed-content fits of CCE:0010 (2,2) news against start time: overtones (left), + LRDW (middle) and + GDWnews
(right) models; see MODELS.
Same noise model and T as 3_mode_content.py; amplitudes referred to the peak (t = 0), median and 90% band.
"""

import bayrnr
import matplotlib.pyplot as plt
import numpy as np

from core import load_cce, lrdw

T0S = np.arange(-20.0, 60.1, 1.0)
T = 100.0

wf = load_cce("0010")
w_lr = lrdw(wf.chif) / wf.Mf     # custom frequencies are in data units
LR, GDW, Q0, Q1 = (2, 2, w_lr.real, w_lr.imag), (2, 2, "GDWnews"), (2, 2, 0, 1), (2, 2, 1, 1)
MODELS = {"(220) + (221)": [Q0, Q1], "(220) + LRDW": [Q0, LR], "(220) + GDW": [Q0, GDW],          # row-major 2 x 3
          "(220) + (221) + (222)": [Q0, Q1, (2, 2, 2, 1)], "(220) + (221) + LRDW": [Q0, Q1, LR],
          "(220) + (221) + GDW": [Q0, Q1, GDW]}
K = bayrnr.GPNoise.pretrained("0010", kind="news")

fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharey=True, layout="constrained")
for ax, (name, modes) in zip(axs.flat, MODELS.items()):
    fits = bayrnr.fit(wf, modes, t0=T0S, T=T, K=K, spherical_modes=[(2, 2)], progress_bar=False)
    content = bayrnr.ModeContent([bayrnr.SelectResult(t0=f.t0, modes=modes, fit=f) for f in fits])
    content.plot_amplitudes(modes, t_ref=0.0, ax=ax)
    ax.set_title(name)
fig.savefig("figs/4_simple_fits.png", dpi=300, bbox_inches="tight")
