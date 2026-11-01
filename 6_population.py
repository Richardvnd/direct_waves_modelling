"""Catalogue summary of 2_catalogue: is there one consistent extra frequency across runs, and which relation describes it?

For every run, content, window and t0: the best extra frequency (maximum of the Gaussian-prior marginal on the fine
grid), its posterior spread under the GP noise model and under a "tempered" likelihood (chi^2 rescaled so the best fit
has chi^2/dof = 1, i.e. treating the remaining model error as noise), and the rational-filter frequency of
direct_waves_LR at the same time. Writes results/6_population.pkl and figures.
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import core

FILTER_CACHE = "/data/vault/rvnd2/Code/direct_waves_LR/results/0a_filtered_frequency_22.npy"


def spread(x, y, dlogL):
    p = np.exp(dlogL - dlogL.max()).reshape(len(x), len(y))
    p /= p.sum()
    px, py = p.sum(1), p.sum(0)
    mx, my = px @ x, py @ y
    return mx, my, np.sqrt(px @ (x - mx) ** 2), np.sqrt(py @ (y - my) ** 2)


COARSE_X = np.linspace(0.1, 1.3, 121)
COARSE_Y = np.linspace(0.0, 1.2, 121)


def sensitivity(f, chif):
    """How special the light-ring and horizon frequencies are on the coarse map: fraction of grid frequencies doing
    better (percentile), their share of the best Delta chi^2, and the area doing at least 90% as well as the best."""
    from scipy.interpolate import RegularGridInterpolator

    d = f["coarse_dchi2"].reshape(len(COARSE_X), len(COARSE_Y)).astype(float)
    interp = RegularGridInterpolator((COARSE_X, COARSE_Y), d, bounds_error=False, fill_value=np.nan)
    out = {}
    for name, w in (("lr", core.dw_lr(chif)), ("horizon", core.horizon(chif))):
        v = float(interp([w.real, min(-w.imag, COARSE_Y[-1])])[0])
        out[f"{name}_rank"] = float(np.mean(d > v))
        out[f"{name}_share"] = v / d.max() if d.max() > 0 else np.nan
    cell = (COARSE_X[1] - COARSE_X[0]) * (COARSE_Y[1] - COARSE_Y[0])
    out["area90"] = float(np.sum(d >= 0.9 * d.max()) * cell) if d.max() > 0 else np.nan
    return out


def collect():
    sims = {r["id"]: r for r in core.read_sims()}
    filt = np.load(FILTER_CACHE, allow_pickle=True).item()
    rows = []
    for path in sorted(glob.glob(os.path.join(core.RESULTS, "2_catalogue", "*.pkl"))):
        d = core.read(os.path.relpath(path, core.RESULTS))
        sim, chif = d["sim"], d["chif"]
        lr = core.light_ring(chif)
        fd = filt.get(sim)
        for (content, T, t0), f in d["fits"].items():
            x, y = f["fine_x"], f["fine_y"]
            i = int(np.argmax(f["fine_dlogL"]))
            bx, by = x[i // len(y)], y[i % len(y)]
            gp = spread(x, y, f["fine_dlogL"])
            dof = f["n_data"]
            chi2_after = f["chi2_qnm"] - f["fine_dchi2"].max()
            temp = dof / max(chi2_after, 1e-300)
            tp = spread(x, y, 0.5 * temp * (f["fine_dchi2"] - f["fine_dchi2"].max()))
            row = dict(sim=sim, chif=chif, q=sims[sim]["q"], content=content, T=T, t0=t0, re=bx, im=by,
                       chi2dof_qnm=f["chi2_qnm"] / dof, chi2dof_free=chi2_after / dof,
                       logZ_free=f["logZ_free"], logZ_next=f["logZ_next"], **sensitivity(f, chif),
                       gp_sd=gp[2:], temp_sd=tp[2:], frac=f["fine_dchi2"].max() / f["chi2_qnm"],
                       X=bx / lr.real, Y=by / -lr.imag, temp=temp, at_edge=(i // len(y) in (0, len(x) - 1)) or
                       (i % len(y) in (0, len(y) - 1)))
            if fd is not None:
                t, w = fd["t"], fd["modes"][(2, 2)]["omega"]
                k = np.argmin(np.abs(t - t0))
                win = (t >= t0) & (t < t0 + T)
                z = np.abs(fd["modes"][(2, 2)]["filtered"][win]) ** 2
                wavg = np.sum(z * w[win]) / np.sum(z)
                row.update(filter_now=w[k], filter_avg=wavg)
            rows.append(row)
    return rows


def table(rows, **sel):
    return [r for r in rows if all(r[k] == v for k, v in sel.items())]


def summary(rows):
    out = {}
    keys = sorted({(r["content"], r["T"], r["t0"]) for r in rows})
    for key in keys:
        rs = [r for r in table(rows, content=key[0], T=key[1], t0=key[2]) if not r["at_edge"]]
        X, Y = np.array([r["X"] for r in rs]), np.array([r["Y"] for r in rs])
        chif, q = np.array([r["chif"] for r in rs]), np.array([r["q"] for r in rs])
        out[key] = dict(n=len(rs), X=(X.mean(), X.std(), X.std() / np.sqrt(len(X))),
                        Y=(Y.mean(), Y.std(), Y.std() / np.sqrt(len(Y))),
                        rho_X_chif=spearmanr(X, chif)[0], rho_Y_chif=spearmanr(Y, chif)[0],
                        rho_X_q=spearmanr(X, q)[0], rho_Y_q=spearmanr(Y, q)[0],
                        temp_sd=np.median([r["temp_sd"] for r in rs], axis=0),
                        gp_sd=np.median([r["gp_sd"] for r in rs], axis=0),
                        frac=np.median([r["frac"] for r in rs]))
    return out


# Candidate relations for the real and imaginary parts, each with one scale factor fitted across runs.
def candidates(chif):
    lr, hz = core.light_ring(chif), core.horizon(chif)
    w0, w1 = core.kerr((2, 2, 0, 1), chif), core.kerr((2, 2, 1, 1), chif)
    re = {"m Omega_LR": lr.real, "m Omega_H": hz.real, "Re w_220": w0.real, "Re w_221": w1.real, "constant": 1.0}
    im = {"lambda_LR": -lr.imag, "kappa_H": -hz.imag, "-Im w_220": -w0.imag, "-Im w_221": -w1.imag, "constant": 1.0}
    return re, im


def compare_relations(rs, part):
    """Best scale factor and fractional RMS scatter of each candidate relation for the real ('re') or -Im ('im') part."""
    vals = np.array([r[part] for r in rs])
    out = {}
    cands = [candidates(r["chif"])[0 if part == "re" else 1] for r in rs]
    for name in cands[0]:
        ref = np.array([c[name] for c in cands])
        a = np.sum(vals * ref) / np.sum(ref**2)
        out[name] = (a, float(np.sqrt(np.mean((vals / (a * ref) - 1) ** 2))))
    return out


if __name__ == "__main__":
    rows = collect()
    summ = summary(rows)
    core.save(dict(rows=rows, summary=summ), "6_population.pkl")
    print(f"{len({r['sim'] for r in rows})} runs")
    print(f"{'content':>7} {'T':>4} {'t0':>5} {'n':>4} {'X mean':>7} {'X sd':>6} {'Y mean':>7} {'Y sd':>6} "
          f"{'rho(X,chi)':>10} {'rho(Y,chi)':>10} {'rho(X,q)':>8} {'rho(Y,q)':>8} {'frac':>6} {'GP sd(re,im)':>16} {'temp sd':>16}")
    for (c, T, t0), s in summ.items():
        print(f"{c:>7} {T:4.0f} {t0:5.0f} {s['n']:4d} {s['X'][0]:7.3f} {s['X'][1]:6.3f} {s['Y'][0]:7.3f} {s['Y'][1]:6.3f} "
              f"{s['rho_X_chif']:10.2f} {s['rho_Y_chif']:10.2f} {s['rho_X_q']:8.2f} {s['rho_Y_q']:8.2f} {s['frac']:6.3f} "
              f"{s['gp_sd'][0]:8.1e},{s['gp_sd'][1]:7.1e} {s['temp_sd'][0]:8.1e},{s['temp_sd'][1]:7.1e}")
    for key in [("S1", 15.0, 0.0), ("S1", 15.0, 5.0), ("n2", 15.0, 0.0), ("n4", 15.0, 0.0), ("S1", 40.0, 0.0)]:
        rs = [r for r in table(rows, content=key[0], T=key[1], t0=key[2]) if not r["at_edge"]]
        print(key, "real:", {k: f"{a:.3f} ({s:.3f})" for k, (a, s) in compare_relations(rs, "re").items()})
        print(key, "-Im: ", {k: f"{a:.3f} ({s:.3f})" for k, (a, s) in compare_relations(rs, "im").items()})
