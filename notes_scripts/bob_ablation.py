"""BOB news (news-peak clock) PP^(1) calibration with the frequency sweep modified: does the sweep set s*, sigma?"""
import importlib.util, numpy as np, bayrnr
from multiprocessing import Pool
spec = importlib.util.spec_from_file_location("b", "9_bob_test.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
cal, derived = b.cal, b.derived
CHIS = [0.11, 0.33, 0.5, 0.62, 0.72, 0.86, 0.95]
def news(chi, W0fn, taufac=1.0):
    w = bayrnr.kerr.omega(2, 2, 0, 1, chi); tau, Wq = -taufac / w.imag, w.real / 2; W0 = W0fn(chi, Wq)
    s = np.arange(-60, 60, 0.025)
    Om = 0.5 * (Wq + W0) + 0.5 * (Wq - W0) * np.tanh(s / tau)
    N = np.exp(-2j * np.cumsum(Om) * 0.025) / np.cosh(s / tau)
    k = (s >= cal.S_RANGE[0]) & (s < cal.S_RANGE[1])
    return s[k][::4], N[k][::4]
VARIANTS = {
    "BOB (W0 fit)": lambda c, Wq: b.omega_0(c),
    "no sweep (W0 = W_QNM)": lambda c, Wq: Wq,
    "fixed fractional sweep (W0 = 0.7 W_QNM)": lambda c, Wq: 0.7 * Wq,
    "fixed absolute sweep (W0 = W_QNM - 0.06)": lambda c, Wq: Wq - 0.06,
}
def job(args):
    name, c = args
    s, N = news(c, VARIANTS[name])
    return cal.calibrate([(s, N, c)])[0]
if __name__ == "__main__":
    jobs = [(n, c) for n in VARIANTS for c in CHIS]
    with Pool(16) as p:
        out = dict(zip(jobs, p.map(job, jobs)))
    for n in VARIANTS:
        print(f"\n{n}")
        for c in CHIS:
            w = bayrnr.kerr.omega(2, 2, 0, 1, c)
            x = out[(n, c)]; d = derived(x, c)[0]
            sweep = (w.real / 2 - VARIANTS[n](c, w.real / 2))
            print(f"  chi {c:.2f}: a,b,g {x[0]:.3f} {x[1]:.3f} {x[2]:.5f} | s* {d[1]:6.1f} sigma {d[2]:5.1f} | "
                  f"1/|Im w| {-1/w.imag:4.1f} | sweep dW {sweep:.3f}, sweep rate dW*|Im w| {sweep * -w.imag:.4f}")
