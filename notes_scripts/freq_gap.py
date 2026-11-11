import numpy as np, bayrnr, importlib.util, sys

from core import light_ring
spec = importlib.util.spec_from_file_location("b", "9_bob_test.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
exec(open("notes_scripts/plunge.py").read().split("for a in")[0])
def tp_ratio(a):
    ri = isco(a); E, L = EL(ri, a); rLR = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    Om, *_ = quantities(np.array([rLR]), a, E, L); return Om[0] / (light_ring(a).real / 2)
z = np.load("results/1_calibration_data.npz", allow_pickle=True)
nz = np.load("results/7c_news_data.npz", allow_pickle=True)
chi = np.array(z["chif"], float)
rat = []
for s, y, c in zip(z["s"], z["y"], chi):
    f = -np.gradient(np.unwrap(np.angle(y)), s) / 2
    OmLR = light_ring(c).real / 2
    rat.append([np.interp(0, s, f) / OmLR, np.interp(-15, s, f) / OmLR, b.omega_0(c) / OmLR,
                bayrnr.kerr.omega(2, 2, 0, 1, c).real / 2 / OmLR, tp_ratio(c)])
rat = np.array(rat)
edges = np.quantile(chi, np.linspace(0, 1, 7))
print("chi  | NR Omega(strain peak)/Om_LR | NR Omega(s=-15) | BOB Omega_0 | Omega_QNM | test-particle Omega at LR | all / Omega_LR")
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (chi >= lo) & (chi <= hi)
    print(f"{np.median(chi[k]):.2f} | " + " | ".join(f"{v:.3f}" for v in np.median(rat[k], 0)))
