"""Hierarchical combination of the 13_hierarchical_fits posteriors.

Each run's posterior on the extra term's frequency, in units of the (2,2,0) mode (X = Re w / Re w_220,
Y = -Im w / gamma_220), is represented by samples from its grid posterior (coarse grid, with the fine grid replacing it
inside its box). Population model: (X, Y) ~ N(mu + beta (chi_f - CHI_REF), Sigma), Sigma a full 2 x 2 covariance;
flat priors on mu and beta, log-uniform on the standard deviations, uniform on the correlation. Sampled with emcee,
the per-run likelihoods by Monte Carlo over the posterior samples (the per-run priors are uniform in (Re w, -Im w), a
constant in (X, Y) for each run). Writes figs/13_hierarchical.png and prints the population parameters.
"""

import glob
import os

import emcee
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

import core

CHI_REF = 0.5
N_SAMPLES = 300
TIED = {"X": 0.91, "Y": 1.19}
rng = np.random.default_rng(1)
runs = [core.read(os.path.join("13_hierarchical", os.path.basename(f)))
        for f in sorted(glob.glob(os.path.join(core.RESULTS, "13_hierarchical", "*.pkl")))]
print(len(runs), "runs")


def grid_samples(fit, n):
    """Samples of (Re w, -Im w) from the grid posterior (fine grid inside its box, coarse grid outside)."""
    cx, cy, fx, fy = fit["coarse_x"], fit["coarse_y"], fit["fine_x"], fit["fine_y"]
    lc = fit["coarse_dlogL"].astype(float).reshape(len(cx), len(cy))
    lf = fit["fine_dlogL"].reshape(len(fx), len(fy))
    dc = (cx[1] - cx[0]) * (cy[1] - cy[0])
    df = (fx[1] - fx[0]) * (fy[1] - fy[0])
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    outside = ~((CX >= fx[0]) & (CX <= fx[-1]) & (CY >= fy[0]) & (CY <= fy[-1]))
    w_out = np.where(outside, lc, -np.inf).ravel() + np.log(dc)
    w_in = lf.ravel() + np.log(df)
    logw = np.r_[w_out, w_in]
    p = np.exp(logw - logsumexp(logw))
    k = rng.choice(len(p), size=n, p=p)
    pts = np.r_[np.column_stack([CX.ravel(), CY.ravel()]),
                np.column_stack([a.ravel() for a in np.meshgrid(fx, fy, indexing="ij")])][k]
    step = np.where((k < len(w_out))[:, None], [cx[1] - cx[0], cy[1] - cy[0]], [fx[1] - fx[0], fy[1] - fy[0]])
    return pts + (rng.random((n, 2)) - 0.5) * step


def per_run(content, t0, model):
    """(chi, samples (n_run, N_SAMPLES, 2) in (X, Y))."""
    chis, S = [], []
    for d in runs:
        s = grid_samples(d["fits"][(content, t0, model)], N_SAMPLES)
        w = d["w220"]
        S.append(s / [w.real, -w.imag])
        chis.append(d["chif"])
    return np.array(chis), np.array(S)


def log_post(p, chis, S):
    mx, my, bx, by, lsx, lsy, rho = p
    if not (-8 < lsx < 1 and -8 < lsy < 1 and -0.99 < rho < 0.99 and abs(bx) < 3 and abs(by) < 3):
        return -np.inf
    sx, sy = np.exp(lsx), np.exp(lsy)
    dx = S[..., 0] - (mx + bx * (chis - CHI_REF))[:, None]
    dy = S[..., 1] - (my + by * (chis - CHI_REF))[:, None]
    q = (dx**2 / sx**2 - 2 * rho * dx * dy / (sx * sy) + dy**2 / sy**2) / (1 - rho**2)
    logN = -0.5 * q - np.log(2 * np.pi * sx * sy * np.sqrt(1 - rho**2))
    return float(np.sum(logsumexp(logN, axis=1) - np.log(S.shape[1])))


def hierarchical(chis, S):
    med = np.median(S, axis=1)
    x0 = np.r_[np.median(med, axis=0), 0.0, 0.0, np.log(np.std(med, axis=0) + 1e-3), 0.0]
    nw = 32
    p0 = x0 + 1e-3 * rng.standard_normal((nw, 7))
    sampler = emcee.EnsembleSampler(nw, 7, log_post, args=(chis, S))
    sampler.run_mcmc(p0, 1500, progress=False)
    return sampler.get_chain(discard=600, thin=5, flat=True)


results = {}
print(f"population (X = Re w / Re w220, Y = -Im w / gamma220), mean at chi_f = {CHI_REF}; tied model X = 0.91, Y = 1.19")
print(f"{'content':>7} {'t0':>4} {'model':>5} | {'mu_X':>15} {'mu_Y':>15} | {'beta_X':>13} {'beta_Y':>13} | "
      f"{'sigma_X':>7} {'sigma_Y':>7} {'rho':>5} | median per-run sd X, Y")
for content in ("S0", "S1"):
    for t0 in (-5.0, 0.0, 5.0):
        for model in ("G1", "D"):
            chis, S = per_run(content, t0, model)
            chain = hierarchical(chis, S)
            results[(content, t0, model)] = (chis, S, chain)
            m, s = chain.mean(axis=0), chain.std(axis=0)
            sig = np.exp(chain[:, 4:6])
            print(f"{content:>7} {t0:+4g} {model:>5} | {m[0]:.3f} +- {s[0]:.3f}  {m[1]:.3f} +- {s[1]:.3f} | "
                  f"{m[2]:+.2f} +- {s[2]:.2f}  {m[3]:+.2f} +- {s[3]:.2f} | {np.median(sig[:, 0]):7.3f} "
                  f"{np.median(sig[:, 1]):7.3f} {np.median(chain[:, 6]):+.2f} | "
                  f"{np.median(S[..., 0].std(axis=1)):.4f} {np.median(S[..., 1].std(axis=1)):.4f}", flush=True)
core.save({k: (v[0], np.median(v[1], axis=1), v[2]) for k, v in results.items()}, "13_hierarchical_population.pkl")

# Figure: per-run posteriors and the population band against spin, for t0 = 0; population mean against t0.
fig, axs = plt.subplots(2, 4, figsize=(19, 8.5))
cases = [("S0", "G1"), ("S1", "G1"), ("S1", "D")]
for col, (content, model) in enumerate(cases):
    chis, S, chain = results[(content, 0.0, model)]
    grid = np.linspace(0, 1, 50)
    for row, (k, lab) in enumerate((("X", r"Re $\omega$ / Re $\omega_{220}$"), ("Y", r"$-$Im $\omega$ / $\gamma_{220}$"))):
        ax = axs[row, col]
        q = np.percentile(S[..., row], [5, 50, 95], axis=1)
        ax.errorbar(chis, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt="o", ms=3, color="C0", alpha=0.7, lw=0.8)
        mean = chain[:, row][:, None] + chain[:, 2 + row][:, None] * (grid - CHI_REF)
        sd = np.exp(chain[:, 4 + row])[:, None]
        lo, mid, hi = np.percentile(mean, [5, 50, 95], axis=0)
        ax.plot(grid, mid, color="C3", label="population mean")
        ax.fill_between(grid, lo, hi, color="C3", alpha=0.3)
        ax.fill_between(grid, mid - np.median(sd), mid + np.median(sd), color="C3", alpha=0.1, label=r"$\pm\sigma$ scatter")
        if model == "G1":
            ax.axhline(TIED[k], color="k", ls="--", lw=0.8, label="tied model")
        ax.set_xlabel(r"$\chi_f$"); ax.set_ylabel(lab)
        ax.set_title(f"{model}, {content}, $t_0$ = 0")
        ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
for row in range(2):
    ax = axs[row, 3]
    for (content, model), c, ls in zip(cases, ("C0", "C1", "C2"), ("-", "-", "--")):
        t0s = [-5.0, 0.0, 5.0]
        m = [results[(content, t, model)][2][:, row] for t in t0s]
        sig = [np.median(np.exp(results[(content, t, model)][2][:, 4 + row])) for t in t0s]
        ax.errorbar(t0s, [x.mean() for x in m], yerr=sig, color=c, ls=ls, marker="o", capsize=3,
                    label=f"{model}, {content}")
    ax.set_xlabel(r"$t_0 - t_{\rm peak}$  [$M_f$]")
    ax.set_title(r"population mean at $\chi_f$ = 0.5 ($\pm\sigma$ scatter)")
    ax.grid(alpha=0.3)
axs[0, 3].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figs/13_hierarchical.png", dpi=85)
print("Saved -> figs/13_hierarchical.png")
