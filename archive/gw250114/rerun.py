"""Rerun the LVK `ringdown` analyses of GW250114 (arXiv:2509.08099), optionally with the tied Gaussian direct-wave term.

The likelihood inputs (conditioned strain, ACFs, antenna patterns and sample times at each start time) are read from
the LVK result files in the data release (Zenodo 17018009), so the data, noise model and sky location are exactly
theirs. The model settings are copied from their config files, and the sampler settings are ringdown's defaults
(NUTS, dense mass, 4 chains, 1000 warm-up and 1000 draws, doubled until the minimum ESS is reached), as run by
`ringdown_pipe`. The direct-wave term is `ringdown.model.make_model(..., dw=True)` in the `direct-wave` branch of the
local ringdown clone.

    rerun.py MODEL K [--dw]        K = start time in units of t_M (from t_peak), MODEL in MODELS

Writes results/<MODEL>[_dw]/t<K>.npz.
"""

import argparse
import os
import time

import jax

jax.config.update("jax_enable_x64", True)

import arviz as az
import numpy as np
import numpyro
import ringdown as rd
from ringdown import qnms
from ringdown.model import make_model

HERE = os.path.dirname(os.path.abspath(__file__))
LVK = os.path.join(HERE, "lvk_release", "TGR_companion_S250114ax_results", "gw250114_ringdown_results", "results")
OUT = os.path.join(HERE, "results")

T0_REF = 1420878141.235932112     # geocentre t_peak
M_REF = 68.4089747                # detector-frame remnant mass setting the t0 grid (t_M = M_REF T_MSUN)
CHI_REF = 0.68                    # IMR remnant spin (for the 2DS direct-wave term)
T_M = M_REF * qnms.T_MSUN
M_RANGE = dict(m_min=18.4089747, m_max=118.4089747, chi_min=0.0, chi_max=0.99)
K220, K221, K222 = (1, -2, 2, 2, 0), (1, -2, 2, 2, 1), (1, -2, 2, 2, 2)

# model settings as in the LVK config files, plus run settings (min_ess / num_samples)
MODELS = {
    "220": (dict(modes=[K220], a_scale_max=1e-19, **M_RANGE), dict(min_ess=500)),
    "220+221": (dict(modes=[K220, K221], a_scale_max=1e-19, **M_RANGE), dict(min_ess=500)),
    "220+221+222": (dict(modes=[K220, K221, K222], a_scale_max=5e-19, **M_RANGE), dict(min_ess=500)),
    "2DS": (dict(modes=2, a_scale_max=1e-19, f_min=140.0, f_max=280.0, g_min=0.0, g_max=1500.0, mode_ordering="g"),
            dict(min_ess=100)),
    "220+d221": (dict(modes=[K220, K221], a_scale_max=1e-19, df_min=[0.0, -0.8], df_max=[0.0, 0.8],
                      dg_min=[0.0, -0.5], dg_max=[0.0, 0.5], **M_RANGE), dict(num_samples=2500)),
    # not an LVK ringdown run: a post-peak analogue of their full-signal pSEOBNR test (Fig. 4), with deviations in the
    # 220 frequency and damping rate and the 440 frequency and damping rate (ringdown's df, dg = ln(f/f_Kerr),
    # ln(g/g_Kerr)), the 221 kept at its Kerr value
    "d220+221+d440": (dict(modes=[K220, K221, (1, -2, 4, 4, 0)], a_scale_max=1e-19, df_min=[-0.8, 0.0, -0.8],
                           df_max=[0.8, 0.0, 0.8], dg_min=[-0.8, 0.0, -0.8], dg_max=[0.8, 0.0, 0.8], **M_RANGE),
                      dict(min_ess=500)),
}


def lvk_result_path(k):
    """An LVK result at start time k t_M (the data inputs do not depend on the model)."""
    t0 = T0_REF + k * T_M
    for sub in ("220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz",
                "220/start0M_stop30M_step1M_T0.6s_ds4_PSDsrate4kHz"):
        d = os.path.join(LVK, sub, "engine")
        for name in os.listdir(d):
            if abs(float(name) - t0) < 1e-6:
                return os.path.join(d, name, "result.nc")
    raise FileNotFoundError(f"no LVK result at t0 = {k} t_M")


def run_input(k, whitened=True):
    """[times, strains, cholesky factors, Fp, Fc] as ringdown.Fit.run_input builds them; with `whitened`, the inverse
    Cholesky factors for make_model(..., whitened_input=True) (same likelihood to ~1e-12, ten times faster)."""
    r = rd.Result.from_netcdf(lvk_result_path(k))
    cd, ob = r.constant_data, r.observed_data
    assert float(cd["scale"].values[0]) == 1.0
    times = np.asarray(cd["time"].values)
    dt = times[0, 1] - times[0, 0]
    ls = np.array([rd.AutoCovariance(a, delta_t=dt).cholesky for a in np.asarray(cd["acf"].values)])
    if whitened:
        ls = np.array([np.linalg.inv(L) for L in ls])
    return [times, np.asarray(ob["strain"].values), ls, np.asarray(cd["fp"].values), np.asarray(cd["fc"].values)]


def sample(model, inputs, num_samples=1000, min_ess=None, seed=0):
    kws = dict(num_warmup=1000, num_samples=num_samples)
    key = jax.random.PRNGKey(seed)
    while True:
        key, sub = jax.random.split(key)
        mcmc = numpyro.infer.MCMC(numpyro.infer.NUTS(model, dense_mass=True), num_chains=4,
                                  chain_method="parallel", progress_bar=False, **kws)
        mcmc.run(sub, *inputs)
        samples = mcmc.get_samples(group_by_chain=True)
        ess = float(min(np.min(np.asarray(v)) for v in az.ess(az.from_dict(posterior=samples)).values()))
        if min_ess is None or ess >= min_ess:
            return mcmc, ess
        kws = {k: 2 * v for k, v in kws.items()}
        print(f"ess = {ess:.0f} < {min_ess}; rerunning with {kws}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(MODELS))
    p.add_argument("k", type=float)
    p.add_argument("--dw", action="store_true")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args()

    settings, run = MODELS[a.model]
    settings = dict(settings)
    modes = settings.pop("modes")
    if a.dw:
        settings.update(dw=True, dw_dt=a.k * T_M)
        if isinstance(modes, int):
            settings["dw_ref"] = (M_REF, CHI_REF)
    inputs = run_input(a.k)
    model = make_model(modes, whitened_input=True, **settings)

    tic = time.time()
    mcmc, ess = sample(model, inputs, num_samples=run.get("num_samples", 1000), min_ess=run.get("min_ess"),
                       seed=a.seed + int(10 * a.k))
    post = mcmc.get_samples()
    pred = numpyro.infer.Predictive(model, post)(jax.random.PRNGKey(a.seed + 1), *inputs, predictive=True,
                                                 store_h_det=False, store_h_det_mode=False)
    keep = {k: np.asarray(v) for k, v in {**post, **pred}.items()
            if k in ("m", "chi", "f", "g", "df", "dg", "a", "a_scale", "phi", "ellip", "theta", "f_dw", "g_dw")}
    name = a.model + ("_dw" if a.dw else "")
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    path = os.path.join(OUT, name, f"t{a.k:g}.npz")
    np.savez(path, ess=ess, runtime=time.time() - tic, **keep)
    print(f"{name} t0 = {a.k:g} t_M: ess {ess:.0f}, {time.time() - tic:.0f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
