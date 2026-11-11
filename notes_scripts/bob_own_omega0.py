"""BOB news with each run's own Omega_0 = 2 Omega_NR(news peak) - Omega_QNM (BOB: Omega(t_p) = (Omega_QNM + Omega_0)/2)."""
import importlib.util, numpy as np, bayrnr
from multiprocessing import Pool
spec = importlib.util.spec_from_file_location("b", "9_bob_test.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
cal = b.cal
spec2 = importlib.util.spec_from_file_location('s', '../direct_waves_LR/simulations.py'); sm = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(sm)
z = np.load("results/1_calibration_data.npz", allow_pickle=True); chi = np.array(z["chif"], float)
q = np.array([{r['id']: float(r['q']) for r in sm.read_sims()}[r] for r in z['runs']])
nz = np.load("results/7c_news_data.npz", allow_pickle=True); r9 = np.load("results/9_bob_test.npz")
def W0(s, n, d, c):
    fr = -np.gradient(np.unwrap(np.angle(n)), s - d) / 2
    return 2 * np.interp(0, s - d, fr) - bayrnr.kerr.omega(2, 2, 0, 1, c).real / 2
def job(args):
    c, w0 = args
    w = bayrnr.kerr.omega(2, 2, 0, 1, c); tau, Wq = -1 / w.imag, w.real / 2
    s = np.arange(-60, 60, 0.025)
    Om = 0.5 * (Wq + w0) + 0.5 * (Wq - w0) * np.tanh(s / tau)
    N = np.exp(-2j * np.cumsum(Om) * 0.025) / np.cosh(s / tau)
    k = (s >= cal.S_RANGE[0]) & (s < cal.S_RANGE[1])
    return cal.calibrate([(s[k][::4], N[k][::4], c)])[0]
if __name__ == "__main__":
    w0 = np.array([W0(s, n, d, c) for s, n, d, c in zip(nz["s"], nz["n"], nz["d"], chi)])
    with Pool(16) as p:
        P = np.array(p.map(job, list(zip(chi, w0))))
    np.save("results/bob_own_omega0.npy", P)
    Dn, Db, Dfit = b.derived(r9["nr_news_run"], chi), b.derived(P, chi), b.derived(r9["news_run"], chi)
    print("Omega_0 own vs BOB fit: median ratio", np.median(w0 / b.omega_0(chi)).round(3), " corr(w0 own, ln q | chi):")
    for k, lab in ((1, "s*"), (2, "sigma")):
        print(f"{lab}: corr(NR, BOB own W0) {np.corrcoef(Dn[:, k], Db[:, k])[0,1]:+.2f}  vs BOB fitted W0 {np.corrcoef(Dn[:, k], Dfit[:, k])[0,1]:+.2f};"
              f"  median NR-BOBown {np.median(Dn[:, k]-Db[:, k]):+.2f}")
    e = np.quantile(chi, np.linspace(0, 1, 7))
    print("within-bin (chi controlled) corr(NR, BOB-own) for sigma, s*; and corr(BOB-own sigma, ln q):")
    for lo, hi in zip(e[:-1], e[1:]):
        m = (chi >= lo) & (chi <= hi); A = np.column_stack([np.ones(m.sum()), chi[m]])
        res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        print(f"  {np.median(chi[m]):.2f}: sigma {np.corrcoef(res(Dn[m,2]), res(Db[m,2]))[0,1]:+.2f}, s* {np.corrcoef(res(Dn[m,1]), res(Db[m,1]))[0,1]:+.2f}, "
              f"BOB-own sigma vs ln q {np.corrcoef(res(Db[m,2]), res(np.log(q[m])))[0,1]:+.2f}  | medians NR sigma {np.median(Dn[m,2]):.1f} BOB-own {np.median(Db[m,2]):.1f}")
