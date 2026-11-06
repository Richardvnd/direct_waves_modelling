"""Free-frequency search for the fundamental mode in SXS:BBH:0305, with and without the tied Gaussian DW (cf. Fig. 2 of
arXiv:2509.08099).

One damped sinusoid of free complex frequency (Re w, -Im w) in the (2,2) news, fitted from t0 = -20..10 M_f after the
strain peak with T = 100 M_f, either alone or alongside the DW term of dw_term.py fixed at the true remnant (its
amplitude free and marginalised). BayRNR's GP noise model and likelihood (core.ExtraTerm); the free mode's amplitude
has ExtraTerm's Gaussian prior and the frequency a flat prior. The NR error is tiny, so each posterior is far narrower
than any useful global grid: a coarse grid finds the peak, then a local grid is recentred and resized (to +-ZOOM
posterior standard deviations) until the width converges, and that local grid holds the posterior.
Writes results/16_freefreq_0305.pkl.
"""

import numpy as np

import core
import dw_term

SIM = "SXS:BBH:0305"
T0S = np.arange(-20.0, 10.1, 2.5)       # M_f after the strain peak
T = 100.0
RE = (0.2, 0.8)
GAMMA = (-0.15, 0.35)                   # -Im w; negative = growing
N_GRID = (241, 201)                     # coarse search grid
N_LOCAL, ZOOM = 81, 6.0

wf = core.load(SIM)
K = core.noise(SIM)
Mf, chif = wf.Mf, wf.chif
w220 = core.kerr((2, 2, 0, 1), chif)
thetas, re, gamma = core.frequency_grid(re=RE, im=GAMMA, n=N_GRID)
dw = lambda t, Mf, t0: [dw_term.column(t + t0, t0, w220, Mf)]


def moments(p, x, y):
    px, py = p.sum(1), p.sum(0)
    mx, my = px @ x, py @ y
    return mx, my, np.sqrt(px @ (x - mx) ** 2), np.sqrt(py @ (y - my) ** 2)


def local_posterior(term):
    """Posterior on a local grid around the peak, resized until its width converges."""
    p = core.posterior(term(thetas)["dlogL"], N_GRID)
    i, j = np.unravel_index(np.argmax(p), N_GRID)
    c = np.array([re[i], gamma[j]])
    h = 2 * np.array([np.diff(re)[0], np.diff(gamma)[0]])      # half-widths of the local grid
    for _ in range(30):
        th, x, y = core.frequency_grid(re=(c[0] - h[0], c[0] + h[0]), im=(c[1] - h[1], c[1] + h[1]),
                                       n=(N_LOCAL, N_LOCAL))
        p = core.posterior(term(th)["dlogL"], (N_LOCAL, N_LOCAL))
        mx, my, sx, sy = moments(p, x, y)
        i, j = np.unravel_index(np.argmax(p), p.shape)
        cell = 2 * h / (N_LOCAL - 1)
        sd = np.array([sx, sy])
        # unresolved (narrower than ~2 cells): shrink around the peak; otherwise resize to +-ZOOM sd until stable
        new = np.where(sd < 2 * cell, h / 4, ZOOM * sd)
        c = np.where(sd < 2 * cell, [x[i], y[j]], [mx, my])
        if np.all(np.abs(new / h - 1) < 0.1):
            break
        h = new
    else:
        raise RuntimeError("local grid did not converge")
    return p, x, y, (mx, my, sx, sy)


out = dict(sim=SIM, Mf=Mf, chif=chif, w220=w220, t0=T0S, post={})
for name, fixed in (("free", None), ("free+DW", dw)):
    for t0 in T0S:
        p, x, y, (mx, my, sx, sy) = local_posterior(core.ExtraTerm(wf, [], t0 * Mf, T * Mf, K, fixed=fixed))
        out["post"][(name, t0)] = dict(p=p, re=x, gamma=y, mean=(mx, my), sd=(sx, sy))
        print(f"{name:8s} t0 = {t0:+5.1f}: w = {mx:.5f} (+-{sx:.1e}) - {my:.5f} (+-{sy:.1e}) i  "
              f"(Kerr {w220.real:.5f} - {-w220.imag:.5f}i)", flush=True)
core.save(out, "16_freefreq_0305.pkl")
print("Saved -> results/16_freefreq_0305.pkl")
