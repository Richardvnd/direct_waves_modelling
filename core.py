"""Code shared between the numbered scripts."""

import json
import pickle

import bayrnr
import numpy as np

CCE = "/data/rvnd2-2/CCE_data/superrest_data"


def light_ring(chif, m=2):
    """m Omega_LR - i lambda of the prograde equatorial photon orbit (copied from direct_waves_LR/core.py)."""
    r_ph = 2 * (1 + np.cos((2 / 3) * np.arccos(-chif)))
    b_ph = (-2 * chif + r_ph * np.sqrt(chif**2 + r_ph**2 - 2 * r_ph)) / (r_ph - 2)
    delta = r_ph**2 - 2 * r_ph + chif**2
    rpp = 2 * chif**2 - 2 * b_ph**2 + 12 * r_ph**2
    dtdsigma = (chif**2 * r_ph + 2 * chif**2 - 2 * chif * b_ph + r_ph**3) / (r_ph * delta)
    return m / (r_ph**1.5 + chif) - 1j * np.sqrt(rpp / (2 * r_ph**4)) / dtdsigma


def lrdw(chif, m=2):
    """M_f omega of the light-ring direct wave, 0.7283 m Omega_LR - 0.6842 i lambda (arXiv:2610.25176)."""
    lr = light_ring(chif, m)
    return 0.7283 * lr.real + 0.6842j * lr.imag


def horizon(chif, m=2):
    """M_f omega of the original (horizon) direct wave, m Omega_H - i kappa (copied from archive/core.py)."""
    r_plus = 1 + np.sqrt(1 - chif**2)
    return m * chif / (2 * r_plus) - 1j * np.sqrt(1 - chif**2) / (2 * r_plus)


def load_cce(number, kind="news"):
    """bayrnr.Waveform of SXS:BBH_ExtCCE:`number` (e.g. "0010"): superrest frame, Lev5 R2, t = 0 at the (2,2) strain
    peak, the frame and resolution BayRNR's pretrained GP noise models assume."""
    stem = f"{CCE}/SXS:BBH_ExtCCE_superrest:{number}/SXS:BBH_ExtCCE_superrest:{number}_Lev5_R2"
    h = pickle.load(open(f"{stem}_h.pickle", "rb"))
    d = h if kind == "strain" else pickle.load(open(f"{stem}_{kind}.pickle", "rb"))
    meta = json.load(open(f"{stem}_metadata.json"))
    t = np.asarray(d["times"]) - h["times"][np.argmax(np.abs(h[(2, 2)]))]
    return bayrnr.Waveform(t, {lm: np.asarray(v) for lm, v in d.items() if lm != "times"}, Mf=meta["M_f"],
                           chif=np.linalg.norm(meta["chi_f"]), kind=kind)
