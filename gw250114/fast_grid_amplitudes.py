"""Amplitude posteriors of each component of the fast grid fits (fast_grid.py), against start time.

fast_grid.py stores only the (M, chi) posterior; the quadratures and a_scales were marginalised. Here they are drawn
back: (M, chi) from the grid posterior, then an a_scale node with its marginal-likelihood weight at that point, then
the quadratures from their Gaussian conditional, x = s (A^-1 s b + L^-T z) with A = I + s G s = L L^T. The amplitude
of each component is ringdown's a (from the four quadratures, as in ringdown.model), the amplitude at t0.

Each is also extrapolated to the strain peak with the component's own envelope: a e^{g t0} for a QNM, and for the DW
a exp(g_p t0 + gdot t0^2 / 2) with g_p = 1.19 g_220. A component that is the same signal at every start time is then a
constant.

The noise reference: the same draws with the data replaced by noise alone, i.e. the projection b by a draw from
N(0, G) at each (M, chi) sample. It is the amplitude a component would be given if there were no signal in it, so a
component is only measured where its posterior is above it.

    fast_grid_amplitudes.py [MODEL] [--k K ...]       (default 220+221+222, t0 = -20..20 t_M)

Writes results/grid_amplitudes/<MODEL>[_dw].npz: samples of a and the peak amplitude, (n_k, N_DRAW, J), their noise-only
references, and M, chi.
"""

import argparse
import multiprocessing
import os

import jax.numpy as jnp
import numpy as np

import fast_grid as fg

N_DRAW = 4000
OUT = os.path.join(fg.HERE, "results", "grid_amplitudes")
KEYS = ("a", "peak", "a_noise", "peak_noise", "M", "chi")


def a_from_quadratures(apx, apy, acx, acy):
    """ringdown's amplitude: the mean of the two circular-polarisation amplitudes' sum (ringdown.model)."""
    return 0.5 * (np.hypot(acy + apx, acx - apy) + np.hypot(acy - apx, acx + apy))


def draws(model, k, dw, d, rng):
    modes, a_max = fg.MODELS[model]
    r = np.load(os.path.join(fg.OUT, model + ("_dw" if dw else ""), f"t{k:g}.npz"))
    p = np.exp(r["logp"] - r["logp"].max()).ravel()
    cells = rng.choice(p.size, N_DRAW, p=p / p.sum())
    f, g, gd = fg.components(modes, dw, k)
    J = f.shape[1]
    scales, logw = fg.scale_nodes(a_max, J) if J <= fg.MAX_PRODUCT else fg.qmc_nodes(a_max, J)
    s_all = scales[:, np.tile(np.repeat(np.arange(J), 2), 2)]                    # (S, 4J)
    x = np.empty((N_DRAW, 4 * J))
    uniq, inv = np.unique(cells, return_inverse=True)
    G, b = (np.asarray(v) for v in fg.gram(d["t"], d["P"], d["z"], d["fp"], d["fc"],
                                           *(jnp.asarray(v[uniq]) for v in (f, g, gd))))
    eye = np.eye(4 * J)
    x, x_noise = np.empty((N_DRAW, 4 * J)), np.empty((N_DRAW, 4 * J))

    def draw(Linv, logdet, bu, rng):
        """One quadrature draw: an a_scale node by its weight given projection bu, then the Gaussian conditional."""
        v = np.einsum("snm,sm->sn", Linv, s_all * bu[None])                    # L^-1 s b
        ll = 0.5 * np.sum(v**2, 1) - logdet + logw
        w = np.exp(ll - ll.max())
        n = rng.choice(len(w), p=w / w.sum())
        return s_all[n] * (Linv[n].T @ (v[n] + rng.standard_normal(4 * J)))   # s L^-T (v + z)

    for u in range(len(uniq)):
        A = eye + s_all[:, :, None] * G[u][None] * s_all[:, None, :]
        L = np.linalg.cholesky(A)
        Linv = np.linalg.inv(L)
        logdet = np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), 1)
        ev, U = np.linalg.eigh(G[u])
        root = U * np.sqrt(np.clip(ev, 0, None))                               # b_noise = root z ~ N(0, G)
        for row in np.flatnonzero(inv == u):
            x[row] = draw(Linv, logdet, b[u], rng)
            x_noise[row] = draw(Linv, logdet, root @ rng.standard_normal(4 * J), rng)
    t0 = k * fg.T_M
    g0 = g[cells] - gd[cells] * t0                    # the DW's damping at the peak; = g for the QNMs (gd = 0)
    to_peak = np.exp(g0 * t0 + 0.5 * gd[cells] * t0**2)
    a, a_noise = (a_from_quadratures(q[:, 0:2 * J:2], q[:, 1:2 * J:2], q[:, 2 * J::2], q[:, 2 * J + 1::2])
                  for q in (x, x_noise))
    M, chi = np.divmod(cells, len(fg.CHI_GRID))
    return a, a * to_peak, a_noise, a_noise * to_peak, fg.M_GRID[M], fg.CHI_GRID[chi]


def one(job):
    model, k = job
    rng = np.random.default_rng(int(1000 + k))
    d = fg.data(k)
    out = {dw: draws(model, k, dw, d, rng) for dw in (False, True)}
    print(f"{model} t0 = {k:+g}: median a / 1e-20 =", {dw: np.round(np.median(v[0], 0) / 1e-20, 2) for dw, v in out.items()},
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="220+221+222")
    ap.add_argument("--k", type=float, nargs="*", default=list(range(-20, 21)))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(12) as pool:
        out = pool.map(one, [(args.model, k) for k in args.k])
    for dw in (False, True):
        path = os.path.join(OUT, args.model + ("_dw" if dw else "") + ".npz")
        np.savez(path, k=np.array(args.k), **{key: np.array([o[dw][i] for o in out])
                                              for i, key in enumerate(KEYS)})
        print("Saved ->", path)


if __name__ == "__main__":
    main()
