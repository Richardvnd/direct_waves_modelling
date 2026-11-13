"""Free-frequency fit in the calibration setup (0_calibration.py: the five QNMs held at the remnant's values, T = 15 M
windows) with the PP replaced by one free complex frequency, scanned over the start time on the CCE:0010 (2,2) strain,
and compared with the evolving PP^(1) frequency omega^(0) + omega^(1) s (style of direct_waves_LR/5_direct_wave.py)."""

import argparse
import os

import bayrnr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from core import load_cce, pp0, rational_filter
from plot_config import PlotConfig

SIM = "0010"
T0S = np.arange(-20.0, 40.1, 1.0)   # window starts, M from the strain peak
T = 15.0                            # window length, M (as in the calibration)
QNMS = [(2, 2, 0, 1), (2, 2, 1, 1), (2, 2, 0, -1), (2, 2, 1, -1), (3, 2, 0, 1)]   # held fixed, as in the calibration
_, _, GAMMA = bayrnr.core.GDW
DT = 0.1                            # uniform grid for the rational filter, M (as direct_waves_LR)
CACHE = f"results/6_free_frequency_{SIM}.npz"


def residual_fraction(w, s, y, fixed):
    """|y - fit|^2 / |y|^2 over the window, the fixed QNMs plus one damped sinusoid at M omega = w."""
    X = np.exp(-1j * np.outer(s - s[0], [*fixed, w]))
    return np.sum(np.abs(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2) / np.sum(np.abs(y) ** 2)


def free_frequency(s, y, fixed, s0, guesses):
    """Best free M omega over [s0, s0 + T), from the best of several Nelder-Mead starts."""
    w = (s >= s0) & (s < s0 + T)
    cost = lambda x: np.log(residual_fraction(x[0] - 1j * x[1], s[w], y[w], fixed))
    fits = [minimize(cost, (g.real, -g.imag), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10))
            for g in guesses]
    best = min(fits, key=lambda r: r.fun)
    return best.x[0] - 1j * best.x[1]


def pp1(chif, s):
    """Instantaneous M omega_PP(s) = omega^(0) + omega^(1) s of PP^(1)."""
    return pp0(chif) - 1j * GAMMA * s


def scan(s, y, chif, fixed=None):
    fixed = [bayrnr.kerr.omega(*q, chif) for q in QNMS] if fixed is None else fixed
    out, prev = [], pp0(chif)
    for s0 in T0S:   # continuation from the previous start, plus the PP^(1) prediction and omega^(0)
        prev = free_frequency(s, y, fixed, s0, [prev, pp1(chif, s0 + T / 2), pp0(chif)])
        out.append(prev)
    return np.array(out)


parser = argparse.ArgumentParser()
parser.add_argument("--refit", action="store_true", help="ignore the cached scan")
args = parser.parse_args()

wf = load_cce(SIM, "strain")
chif = wf.chif
s, y = wf.times / wf.Mf, np.asarray(wf[(2, 2)])
# the same QNMs removed from the whole waveform by the rational filter (fast, so not cached)
s_u = np.arange(s[0], s[-1], DT)
filtered = rational_filter(s_u, CubicSpline(s, y)(s_u), [bayrnr.kerr.omega(*q, chif) for q in QNMS])
w_inst = 1j * np.gradient(filtered, s_u) / filtered   # instantaneous M omega = i zdot / z of the filtered data

z = np.load(CACHE) if os.path.exists(CACHE) and not args.refit else {}
if "filt" in z:
    w_nr, w_syn, w_filt = z["nr"], z["syn"], z["filt"]
else:
    # free frequency alone (no QNMs held) on the filtered data
    keep = (s_u >= T0S[0]) & (s_u < T0S[-1] + T)
    w_filt = scan(s_u[keep], filtered[keep], chif, fixed=[])
    keep = (s >= T0S[0]) & (s < T0S[-1] + T)
    s, y = s[keep], y[keep]
    w_nr = scan(s, y, chif)
    # the same fit on a pure PP^(1) signal: what the free frequency should return if the data were PP^(1)
    w_syn = scan(s, np.exp(-1j * pp0(chif) * s - 0.5 * GAMMA * s**2), chif)
    os.makedirs("results", exist_ok=True)
    np.savez(CACHE, nr=w_nr, syn=w_syn, filt=w_filt)

config = PlotConfig()
config.apply_style()
fig, (ax_re, ax_im) = plt.subplots(2, 1, sharex=True, figsize=(config.fig_width, 1.5 * config.fig_height),
                                   gridspec_kw=dict(hspace=0.0))
c_nr, c_pp, c_filt = config.colors[1], config.color_bounce, config.colors[5]
s_fine = np.linspace(T0S[0], T0S[-1], 400)
for ax, part in ((ax_re, np.real), (ax_im, lambda w: -np.imag(w))):
    ax.plot(s_fine, part(pp1(chif, s_fine)), color=c_pp, zorder=2)
    ax.plot(s_u, part(w_inst), color=c_filt, lw=0.8, zorder=2)
    ax.plot(T0S, part(w_syn), "o", ms=2.0, mfc="none", mec=c_pp, mew=0.5, zorder=3)
    ax.plot(T0S, part(w_filt), "s", ms=1.8, color=c_filt, mec="k", mew=0.1, zorder=4)
    ax.plot(T0S, part(w_nr), "o", ms=2.2, color=c_nr, mec="k", mew=0.1, zorder=4)
    ax.set_xlim(T0S[0], 20.0)
ax_re.set_ylabel(r"$M\,\mathrm{Re}\,\omega$")
ax_re.set_ylim(0.15, 0.6)
ax_im.set_ylim(-0.05, 0.7)   # late, noise-dominated fits run off the axes
ax_im.set_ylabel(r"$-M\,\mathrm{Im}\,\omega$")
ax_im.set_xlabel(r"$t_0 - t_{\mathrm{peak}}\ [M]$")

handles = [Line2D([], [], marker="o", ls="none", ms=3, color=c_nr, mec="k", mew=0.1, label="free fit (NR)"),
           Line2D([], [], marker="o", ls="none", ms=3, mfc="none", mec=c_pp, mew=0.5,
                  label=r"free fit ($\mathrm{PP}^{(1)}$ signal)"),
           Line2D([], [], marker="s", ls="none", ms=2.6, color=c_filt, mec="k", mew=0.1,
                  label="rational filter, then free fit (NR)"),
           Line2D([], [], color=c_filt, lw=0.8, label=r"rational filter, $i\dot{h}/h$ (NR)"),
           Line2D([], [], color=c_pp, label=r"$\omega^{(1)}_{\mathrm{PP}}(t = t_0)$")]
ax_re.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=6,
             handlelength=1.6, columnspacing=1.0)
fig.savefig("figs/6_free_frequency.pdf", bbox_inches="tight")

i = np.searchsorted(T0S, [-10, 0, 10, 20])
print(f"chi = {chif:.4f}; free fit vs PP^(1)(t0) vs PP^(1)-signal fit")
for k in i:
    print(f"  t0 = {T0S[k]:+.0f}: {w_nr[k]:.4f}  {pp1(chif, T0S[k]):.4f}  {w_syn[k]:.4f}")
