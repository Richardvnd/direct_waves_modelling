"""Direct-wave frequency tracks of ten aligned SXS runs, as in arXiv:2610.25176 Fig. 2 but unscaled, and the tied
Gaussian term (dw_term.py) on the same runs.

NR: news (2,2), t = 0 at the (2,2) strain peak, every m = 2 QNM with l <= 6, n <= 2, both senses removed by the
compensated rational filter on a grid in M_f (as 9_frequency_tracks / direct_waves_LR/0a). The track runs from the
peak of the filtered amplitude to the first maximum of -Im w, or to 1% of the peak amplitude (Fig. 2).
Model: the tied Gaussian exp(-i w_p s - GDOT s^2 / 2), whose instantaneous frequency is w_p - i GDOT s; it is also
passed through the same filter on the same grid, since the filter itself bends frequencies. Both are evaluated over
each NR track's time span.

Needs the runs in the local sxs cache (downloaded on first use). Writes results/14_fig2_tracks.pkl.
"""

import warnings

import bayrnr
import numpy as np

import core
import dw_term

# one run per spin band, chi_f ~ 0.01 ... 0.95 (aligned list of simulations.txt); 0305 is Fig. 2's reference track
SIMS = ["SXS:BBH:1449", "SXS:BBH:2569", "SXS:BBH:2136", "SXS:BBH:2145", "SXS:BBH:2089",
        "SXS:BBH:1167", "SXS:BBH:0305", "SXS:BBH:2160", "SXS:BBH:2099", "SXS:BBH:0178"]
FILTER_MODES = [(l, 2, n, p) for l in range(2, 7) for n in range(3) for p in (1, -1)]
T_START = -500.0         # M_f; the inspiral before this is dropped (it only costs FFT length)
T_TAPER = 50.0
AMP_CUT = 1e-2


def track(t, z, w):
    """Slice from the peak of |z| to the first maximum of -Im w, or to AMP_CUT of the peak."""
    peak = np.argmax(np.abs(z))
    end = peak + np.argmax(np.diff(-w.imag[peak:]) < 0) + 1
    faint = np.abs(z[peak:end]) < AMP_CUT * np.abs(z[peak])
    if faint.any():
        end = peak + np.argmax(faint)
    return slice(peak, end)


def filtered(t, z, chif):
    zf = core.rational_filter(t, z, [core.kerr(m, chif) for m in FILTER_MODES], t_taper=T_TAPER)
    return zf, core.instantaneous_frequency(t, zf)


out = {}
for sim in SIMS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = bayrnr.load_sxs(sim, kind="news", download=True)
    Mf, chif = wf.Mf, wf.chif
    t = np.asarray(wf.times) / Mf
    keep = t >= T_START
    t, z = t[keep], np.asarray(wf[(2, 2)])[keep]
    w220 = core.kerr((2, 2, 0, 1), chif)

    zf, wf_nr = filtered(t, z, chif)
    zm = dw_term.column(t, 0.0, w220, 1.0)
    zmf, wmf = filtered(t, zm, chif)
    # Both model curves are taken over the NR track's times: the filtered term's own amplitude peak sits at
    # t ~ -40 M_f (its Gaussian pre-peak tail), so track() on it would end long before the NR window.
    nr = track(t, zf, wf_nr)
    out[sim] = dict(chif=chif, Mf=Mf, t=t[nr], omega=wf_nr[nr], amp=np.abs(zf[nr]) / np.abs(zf[nr][0]),
                    model=dw_term.omega_p(w220) - 1j * dw_term.GDOT * t[nr], model_filt=wmf[nr],
                    model_filt_amp=np.abs(zmf[nr]) / np.abs(zmf).max(), w220=w220, lr=core.light_ring(chif))
    print(f"{sim}  chi_f = {chif:.3f}  track t = {t[nr][0]:+.1f}..{t[nr][-1]:+.1f} M_f", flush=True)

core.save(out, "14_fig2_tracks.pkl")
print("Saved -> results/14_fig2_tracks.pkl")
