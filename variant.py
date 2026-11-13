"""Settings shared by Figs. 4-6, with environment overrides for comparison runs that leave the paper outputs untouched.

Paper settings: SXS:CCE:0001 news, BayRNR's pretrained white-noise (WN) model, PP constants bayrnr.core.GDW (the
spin-weighted news calibration). Overrides, e.g. PP_SIM=0010 PP_NOISE=GP python 5_mode_content.py
-> figs/5_mode_content_0010_GP.pdf:
    PP_SIM    another CCE simulation ("0010", ...)
    PP_NOISE  GP or WN (BayRNR pretrained noise kernels)
    PP_OWN=1  the simulation's own per-run calibration (0_calibration.py --per-run, news) instead of GDW"""

import os

import bayrnr

SIM_DEFAULT, NOISE_DEFAULT = "0001", "WN"
SIM = os.environ.get("PP_SIM", SIM_DEFAULT)
NOISE = os.environ.get("PP_NOISE", NOISE_DEFAULT)
OWN = os.environ.get("PP_OWN", "0") == "1"
if OWN:
    import numpy as np

    z = np.load("results/0_calibration_fits_news.npz", allow_pickle=True)
    i = [k for k, r in enumerate(map(str, z["runs"])) if "CCE" in r and r.endswith(SIM)][0]
    bayrnr.core.GDW = tuple(float(v) for v in z["per_run"][i])
TAG = "".join([f"_{SIM}" if SIM != SIM_DEFAULT else "", f"_{NOISE}" if NOISE != NOISE_DEFAULT else "",
               "_own" if OWN else ""])
