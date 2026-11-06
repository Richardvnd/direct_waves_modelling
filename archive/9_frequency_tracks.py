"""The tied Gaussian term against the filtered non-QNM frequency tracks of arXiv:2610.25176 Fig. 2, unscaled.

NR: direct_waves_LR's 0a cache (news (2,2), remnant frame, every m = 2 QNM with l <= 6, n <= 2, both senses removed by
the compensated rational filter), tracks from the filtered-amplitude peak to the first maximum of -Im w or 1% of the
peak amplitude, as in direct_waves_LR/4_freq_evolution.
Model: the tied Gaussian exp(-i w_p s - GDOT s^2 / 2), w_p = 0.91 Re w_220 - 0.55 i lambda, whose instantaneous
frequency is w_p - i GDOT s. Since the filter itself bends frequencies, the term is also passed through the same filter
on the same grid. Writes figs/9_frequency_tracks.png and prints the track slopes.
"""

import matplotlib.pyplot as plt
import numpy as np

import core

CACHE = "/data/vault/rvnd2/Code/direct_waves_LR/results/0a_filtered_frequency_22.npy"
TARGET_SPINS = (0.01, 0.2, 0.3, 0.4, 0.5, 0.6, 0.69, 0.76, 0.86, 0.92)
GDOT = 0.008
A_RE, A_IM = 0.91, 0.55
FILTER_MODES = [(l, 2, n, p) for l in range(2, 7) for n in range(3) for p in (1, -1)]
T_TAPER = 50.0
AMP_CUT = 1e-2


def track(d):
    """(t, w, |z|/peak) from the filtered-amplitude peak to the first maximum of -Im w or AMP_CUT."""
    t, z, w = d["t"], d["modes"][(2, 2)]["filtered"], d["modes"][(2, 2)]["omega"]
    peak = np.argmax(np.abs(z))
    end = peak + np.argmax(np.diff(-w.imag[peak:]) < 0) + 1
    faint = np.abs(z[peak:end]) < AMP_CUT * np.abs(z[peak])
    if faint.any():
        end = peak + np.argmax(faint)
    return t[peak:end], w[peak:end], np.abs(z[peak:end]) / np.abs(z[peak])


def tied(chif):
    return A_RE * core.kerr((2, 2, 0, 1), chif).real - 1j * A_IM * -core.light_ring(chif).imag


def filtered_model(t, chif):
    """Instantaneous frequency of the tied term after the same filter, on the cache's grid (t in M_f)."""
    z = np.exp(-1j * tied(chif) * t - 0.5 * GDOT * t**2)
    zf = core.rational_filter(t, z, [core.kerr(m, chif) for m in FILTER_MODES], t_taper=T_TAPER)
    return zf, core.instantaneous_frequency(t, zf)


cache = np.load(CACHE, allow_pickle=True).item()
aligned = {k: d for k, d in cache.items() if d["type"] == "aligned"}
spins = {k: abs(d["chif"]) for k, d in aligned.items()}
sims = []
for target in TARGET_SPINS:
    sims.append(min((k for k in spins if k not in sims), key=lambda k: abs(spins[k] - target)))

cmap, norm = plt.colormaps["viridis"], plt.Normalize(0, 1)
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
print(f"{'sim':>22} {'chi':>5} | {'Re w(0) NR':>10} {'model':>6} | {'-Im w(0) NR':>11} {'model':>6} | "
      f"slope d(-Im w)/dt NR, filtered model (fit over the NR track), model = {GDOT}")
for sim in sims:
    d = aligned[sim]
    chif = spins[sim]
    c = cmap(norm(chif))
    t, w, amp = track(d)
    zf, wf = filtered_model(d["t"], chif)
    wm = tied(chif) - 1j * GDOT * d["t"]
    # the filtered model over its own track (peak of the filtered term onward), and the analytic line over the NR track
    pm = np.argmax(np.abs(zf))
    em = pm + np.argmax(np.abs(zf[pm:]) < AMP_CUT * np.abs(zf[pm]))
    inside = (d["t"] >= t[0]) & (d["t"] <= t[-1])
    for ax, f in ((axs[0], lambda x: x.real), (axs[1], lambda x: -x.imag)):
        ax.plot(t, f(w), color=c, lw=1.4)
        ax.plot(d["t"][inside], f(wm[inside]), color=c, lw=0.9, ls="--")
        ax.plot(d["t"][pm:em], f(wf[pm:em]), color=c, lw=0.9, ls=":")
    axs[2].plot(w.real, -w.imag, color=c, lw=1.4)
    axs[2].plot(wm[inside].real, -wm[inside].imag, color=c, lw=0.9, ls="--")
    axs[2].plot(wf[pm:em].real, -wf[pm:em].imag, color=c, lw=0.9, ls=":")
    i0 = np.argmin(np.abs(d["t"]))
    slope_nr = np.polyfit(t, -w.imag, 1)[0]
    on = inside & (np.arange(len(d["t"])) >= pm) & (np.arange(len(d["t"])) < em)
    slope_fm = np.polyfit(d["t"][on], -wf[on].imag, 1)[0] if on.sum() > 5 else np.nan
    print(f"{sim:>22} {chif:5.2f} | {d['modes'][(2, 2)]['omega'][i0].real:10.3f} {tied(chif).real:6.3f} | "
          f"{-d['modes'][(2, 2)]['omega'][i0].imag:11.3f} {-tied(chif).imag:6.3f} | {slope_nr:.4f} {slope_fm:.4f}  "
          f"track t = {t[0]:+.1f}..{t[-1]:+.1f}")

axs[0].set_xlabel("t - t_peak(strain)  [M_f]"); axs[0].set_ylabel("M_f Re w")
axs[1].set_xlabel("t - t_peak(strain)  [M_f]"); axs[1].set_ylabel("-M_f Im w")
axs[2].set_xlabel("M_f Re w"); axs[2].set_ylabel("-M_f Im w")
for ax in axs[:2]:
    ax.set_xlim(-10, 40)
axs[0].set_ylim(0.2, 0.75); axs[1].set_ylim(0, 0.7); axs[2].set_xlim(0.2, 0.75); axs[2].set_ylim(0, 0.7)
axs[0].plot([], [], "k-", label="NR, filtered residual (Fig. 2 tracks)")
axs[0].plot([], [], "k--", label="tied Gaussian: 0.91 Re w220 - i(0.55 lambda + 0.008 t)")
axs[0].plot([], [], "k:", label="tied Gaussian after the same filter")
axs[0].legend(fontsize=8, loc="upper right")
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label="chi_f", pad=0.01)
fig.savefig("figs/9_frequency_tracks.png", dpi=90, bbox_inches="tight")
print("Saved -> figs/9_frequency_tracks.png")
