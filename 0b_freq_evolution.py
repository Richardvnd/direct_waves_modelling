"""Filtered (2,2) frequency tracks in the complex plane, as direct_waves_LR/4_freq_evolution.py ("raw" panel), but
extended back before the filtered-amplitude peak (dot). The filtered amplitude dips 12-17 M_f before its peak, and
i zdot / z is not a frequency near the dip, so each track starts once the amplitude has recovered to AMP_START of the
peak after the last dip (7.8-10.2 M_f before the peak, 10-90%), capped at T_BEFORE. Uses that repo's cached filtering (news,
QNMs with l <= 6, n <= 2 removed; Sun et al. arXiv:2608.23209); precessing runs left out as there.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, TwoSlopeNorm

CACHE = "/data/vault/rvnd2/Code/direct_waves_LR/results/0a_filtered_frequency_22.npy"
T_BEFORE = 30.0      # M_f before the filtered-amplitude peak, at most
AMP_START = 0.5      # fraction of the peak amplitude a track starts at, after the last dip
AMP_CUT = 1e-2       # as 4_freq_evolution: stop where the amplitude falls below this fraction of its peak...
# ...or at the first maximum of -Im omega after the peak. Spin colours as 4_freq_evolution.
SPIN_NORM = plt.Normalize(0.0, 1.0)
SPIN_CMAP = ListedColormap(plt.colormaps["managua"](TwoSlopeNorm(vmin=-0.4, vcenter=0.69, vmax=1.0)(np.linspace(0, 1, 256))))


def track(d):
    """omega from T_BEFORE before the filtered-amplitude peak to the end rule above, and t - t_peak."""
    t, z, omega = d["t"], d["modes"][(2, 2)]["filtered"], d["modes"][(2, 2)]["omega"]
    peak = np.argmax(np.abs(z))
    end = peak + np.argmax(np.diff(-omega.imag[peak:]) < 0) + 1
    faint = np.abs(z[peak:end]) < AMP_CUT * np.abs(z[peak])
    if faint.any():
        end = peak + np.argmax(faint)
    a = np.abs(z[: peak + 1])
    dips = np.where((a[1:-1] < a[:-2]) & (a[1:-1] < a[2:]))[0] + 1      # amplitude minima before the peak
    after = dips[-1] + 1 if len(dips) else 0
    start = max(np.searchsorted(t, t[peak] - T_BEFORE), after + np.argmax(a[after:] >= AMP_START * a[-1]))
    return omega[start:end], t[start:end] - t[peak]


cache = np.load(CACHE, allow_pickle=True).item()
plt.style.use("stylesheet.mplstyle")
fig, ax = plt.subplots(figsize=(4.2, 3.6))
tracks = [(*track(d), abs(d["chif"])) for d in cache.values() if d["type"] != "precessing"]
t_lo, t_hi = min(t[0] for _, t, _ in tracks), max(t[-1] for _, t, _ in tracks)
for omega, t, chif in tracks:
    # opacity fades with time from the peak, on one clock for all tracks: opaque at the earliest start
    rgba = np.tile(SPIN_CMAP(SPIN_NORM(chif)), (len(t) - 1, 1))
    rgba[:, 3] = np.interp(t[1:], [t_lo, t_hi], [1.0, 0.1])
    xy = np.c_[omega.real, -omega.imag]
    ax.add_collection(LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), colors=rgba, lw=0.7))
ax.autoscale()
ax.axhline(0, color="k", lw=0.5, ls=":")
ax.set_xlabel(r"$M_f\,\mathrm{Re}\,\omega$")
ax.set_ylabel(r"$-M_f\,\mathrm{Im}\,\omega$")
fig.colorbar(plt.cm.ScalarMappable(SPIN_NORM, SPIN_CMAP), ax=ax, label=r"$\chi_f$", pad=0.02)
# opacity bar: black at opacity 1 to (nearly) white at 0.1, i.e. black lines at that opacity on white
grey = 1 - np.linspace(1.0, 0.1, 256)
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(t_lo, t_hi), ListedColormap(np.c_[grey, grey, grey])), ax=ax,
             label=r"$(t - t_\mathrm{peak})/M_f$ (opacity)", location="top", pad=0.02)
fig.savefig("figs/0b_freq_evolution.png", dpi=300, bbox_inches="tight")
