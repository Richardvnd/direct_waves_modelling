"""Fig. 1 of arXiv:2510.13954 (the QNM content against start time) with BayRNR, with and without the tied Gaussian DW.

    18_mode_content.py SIM [--dw] [--advanced] [--t0 T0 ...]      e.g. SIM = SXS:BBH:0305 or SXS:BBH_ExtCCE:0010

Settings of the paper: news, remnant fixed to the NR values, T = 100 M, threshold 0.9999, prograde overtones added in
order up to n = 6 (retrograde in any order), the target harmonics (l, l) for l = 2..LMAX (the loudest at each l, up to
the l holding >= 99% of the radiated energy) and their (l+1, l) neighbours fitted together. The paper's 0010 is a
superrest-frame CCE run (LMAX = 6, t0 = 0..60); SXS:BBH:0305 is an extrapolated run with the GP of core.noise
(LMAX = 4: l <= 4 holds 99.8% of the energy; the run ends at 152 M, so t0 = 0..50). Candidates: (l, m, n, +-) for every fitted (l, m) and n <= 6, a constant per
harmonic, the quadratic (220)^2, 220 x 330, (330)^2, 220 x 440 and the cubic (220)^3 (eligible once their parents are
in the model). The search starts from the fundamental (l, l, 0, +) of each target harmonic.

--advanced adds BayRNR's two newer options of `select`: the look-elsewhere correction (the best of k candidates must
pass threshold**(1/k)) and pruning (after the forward search, drop selected modes whose significance in the final
model is below threshold).

--dw adds the tied Gaussian direct wave (dw_term.py) as one more candidate, in the (2,2) harmonic only (it is
calibrated there), always eligible. BayRNR has no mode with a quadratic envelope, so it enters as a custom-frequency
mode at w_p and bayrnr.core.bases is wrapped to multiply that one column by exp[-gdot ((s0 + t/M_f)^2 - s0^2) / 2]
(t from t0, as BayRNR's window times), which makes it dw_term.column. Each start time runs in its own process, which
sets s0.

Writes results/18_mode_content_<sim>[_dw][_advanced].pkl: per t0 the selected modes, the selection history and the
final fit's posterior-predictive p-value.
"""

import argparse
import multiprocessing
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

T = 100.0
THRESHOLD = 0.9999
N_MAX = 6
SETTINGS = {"SXS:BBH:0305": dict(lmax=4, t0=np.arange(0.0, 50.1, 1.0)),
            "SXS:BBH_ExtCCE:0010": dict(lmax=6, t0=np.arange(0.0, 60.1, 1.0))}
NONLINEAR = [(2, 2, 0, 1, 2, 2, 0, 1), (2, 2, 0, 1, 3, 3, 0, 1), (3, 3, 0, 1, 3, 3, 0, 1), (2, 2, 0, 1, 4, 4, 0, 1),
             (2, 2, 0, 1) * 3]


def harmonics(sim):
    """(targets, all fitted harmonics)."""
    lmax = SETTINGS.get(sim, dict(lmax=4))["lmax"]
    targets = [(l, l) for l in range(2, lmax + 1)]
    return targets, targets + [(l + 1, l) for l in range(2, lmax + 1)]


def candidates(spherical_modes, dw_label=None):
    linear = [(l, m, n, p) for (l, m) in spherical_modes for n in range(N_MAX + 1) for p in (1, -1)]
    ms = {m for _, m in spherical_modes}
    # nonlinear QNMs whose m (the sum of their parents') is in a fitted harmonic
    nonlinear = [q for q in NONLINEAR if sum(q[1::4]) in ms]
    out = linear + [tuple(lm) for lm in spherical_modes] + nonlinear
    return out + ([dw_label] if dw_label else [])


_state = {}


def setup(sim, dw):
    """Per process: data, noise and (with dw) the wrapped bases; returns (wf, K, dw_label)."""
    if sim in _state:
        return _state[sim]
    import bayrnr
    import bayrnr.core

    import core
    import dw_term

    if sim.startswith("raw:"):          # Ext-CCE not in the superrest frame (bayrnr download); for testing only
        wf = bayrnr.load_ext_cce(sim[4:], kind="news")
        K = bayrnr.GPNoise.pretrained(sim[4:], kind="news")
    else:
        wf, K = core.load(sim, kind="news"), core.noise(sim, kind="news")
    label = None
    if dw:
        omega = dw_term.omega_p(core.kerr((2, 2, 0, 1), wf.chif)) / wf.Mf     # simulation units, as BayRNR's custom
        label = (2, 2, float(omega.real), float(omega.imag))
        original = bayrnr.core.bases

        def bases(t, omega_all, mu, dmu):
            B0, B1, B2 = original(t, omega_all, mu, dmu)
            hit = np.isclose(np.asarray(omega_all), label[2] + 1j * label[3], rtol=0, atol=1e-13)
            if not hit.any():
                return B0, B1, B2
            s0 = _state["t0"] / wf.Mf
            s = s0 + np.asarray(t) / wf.Mf
            env = np.where(hit[:, None], np.exp(-0.5 * dw_term.GDOT * (s**2 - s0**2))[None, :], 1.0)[None]
            return B0 * env, B1 * env, B2 * env

        bayrnr.core.bases = bases
    _state[sim] = (wf, K, label)
    return _state[sim]


def one(job):
    sim, t0, dw, advanced = job
    import bayrnr

    wf, K, label = setup(sim, dw)
    _state["t0"] = t0
    targets, sph = harmonics(sim.replace("raw:", ""))
    res = bayrnr.select(wf, candidates(sph, label), t0, T, modes=[(l, l, 0, 1) for l, _ in targets], K=K,
                        spherical_modes=sph, threshold=THRESHOLD, candidate_type="prograde_sequential", n_max=N_MAX,
                        look_elsewhere=advanced, prune=advanced, progress_bar=False)
    p = None if res.fit is None else res.fit.p_value
    print(f"{sim} t0 = {t0:g}: {len(res.modes)} modes, p = {p}", flush=True)
    return dict(t0=t0, modes=[tuple(m) for m in res.modes], history=res.history, p_value=p, dw_label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--dw", action="store_true")
    ap.add_argument("--advanced", action="store_true")
    ap.add_argument("--t0", type=float, nargs="*")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    t0s = a.t0 or list(SETTINGS.get(a.sim, dict(t0=np.arange(0.0, 50.1, 1.0)))["t0"])
    jobs = [(a.sim, t0, a.dw, a.advanced) for t0 in t0s]
    with multiprocessing.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        out = sorted(pool.map(one, jobs, chunksize=1), key=lambda r: r["t0"])
    import core

    tag = a.sim.split(":")[-1] + ("_dw" if a.dw else "") + ("_advanced" if a.advanced else "")
    core.save(dict(sim=a.sim, dw=a.dw, advanced=a.advanced, results=out), f"18_mode_content_{tag}.pkl")
    print(f"Saved -> results/18_mode_content_{tag}.pkl")


if __name__ == "__main__":
    main()
