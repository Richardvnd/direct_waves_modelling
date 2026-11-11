"""Equatorial prograde plunge from the Kerr ISCO (M = 1). Oshita/Nakamoto source-driven frequency
omega_G = m (Omega - b Omega_H)/(1 - b) + 2 i kappa b/(1 - b), b = dr*/dt < 0, evaluated along the plunge."""
import numpy as np
from core import light_ring
m = 2
def isco(a):
    z1 = 1 + (1 - a**2)**(1/3) * ((1 + a)**(1/3) + (1 - a)**(1/3)); z2 = np.sqrt(3 * a**2 + z1**2)
    return 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2))
def EL(r, a):   # circular prograde orbit
    v = np.sqrt(r**1.5 - 3 * np.sqrt(r) + 2 * a)  # denominators
    E = (r**1.5 - 2 * np.sqrt(r) + a) / (r**0.75 * v); L = (r**2 - 2 * a * np.sqrt(r) + a**2) / (r**0.75 * v)
    return E, L
def quantities(r, a, E, L):
    D = r**2 - 2 * r + a**2
    P = E * (r**2 + a**2) - a * L
    R = P**2 - D * (r**2 + (L - a * E)**2)
    dr = -np.sqrt(np.maximum(R, 0)) / r**2
    dphi = (a * P / D - (a * E - L)) / r**2
    dt = ((r**2 + a**2) * P / D - a * (a * E - L)) / r**2
    Om = dphi / dt; b = dr / dt * (r**2 + a**2) / D
    return Om, b, dt, dr
for a in (0.1, 0.33, 0.5, 0.69, 0.86, 0.95):
    rp = 1 + np.sqrt(1 - a**2); OmH = a / (2 * rp); kap = np.sqrt(1 - a**2) / (2 * rp)
    ri = isco(a); E, L = EL(ri, a)
    rLR = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    lr = light_ring(a); lam = -lr.imag
    # integrate t(r), u(r) from just inside ISCO down to near the horizon
    r = np.linspace(ri * 0.999, rp * 1.0005, 200001)
    Om, b, dt, dr = quantities(r, a, E, L)
    wG = m * (Om - b * OmH) / (1 - b) + 2j * kap * b / (1 - b)
    t = np.concatenate([[0], np.cumsum(0.5 * (dt[1:] / dr[1:] + dt[:-1] / dr[:-1]) * np.diff(r))])
    rs = r + (2 * 1 / (rp - (1 - np.sqrt(1 - a**2)))) * (rp * np.log(r - rp) - (1 - np.sqrt(1 - a**2)) * np.log(r - (1 - np.sqrt(1 - a**2))))
    u = t - rs
    k = np.argmin(abs(r - rLR))
    du = np.gradient(u)
    dImdu = np.gradient(-wG.imag) / du
    # where does Re wG reach 0.86 m Om_LR, and u-time between ISCO-ish and LR, LR and horizon-ish
    print(f"chi {a:.2f} r_isco {ri:.2f} r_LR {rLR:.2f} | at LR: Om/Om_LR {Om[k]/lr.real*m:.3f} b {b[k]:+.2f} "
          f"ReWG/mOm_LR {wG[k].real/lr.real:.3f} decay/lam {-wG[k].imag/lam:.3f} d(decay)/du {dImdu[k]:.4f} | "
          f"mOm_H/mOm_LR {m*OmH/lr.real:.3f} kappa/lam {kap/lam:.2f} | u(LR)-u(r=1.5 r_LR) {u[k]-u[np.argmin(abs(r-min(1.5*rLR, ri*0.99)))]:.1f}")

print("\nTaylor expansion of the Oshita phase about the LR crossing (u from LR crossing):")
print(" chi | beta_eff = decay/lam | gamma_eff = d decay/du | d Re/du | s* = -beta lam/gamma | sigma | Re/mOmLR at u=-10,0,+5 | NR bin (beta, gamma, s*, sigma)")
nrb = {0.1: (0.767, 0.0068, -21.6, 12.1), 0.33: (0.739, 0.0071, -19.8, 11.9), 0.5: (0.723, 0.0083, -16.2, 11.0),
       0.69: (0.645, 0.0112, -9.9, 9.5), 0.86: (0.356, 0.0166, -3.2, 7.8), 0.95: (np.nan,) * 4}
for a in (0.1, 0.33, 0.5, 0.69, 0.86, 0.95):
    rp = 1 + np.sqrt(1 - a**2); rm = 1 - np.sqrt(1 - a**2); OmH = a / (2 * rp); kap = np.sqrt(1 - a**2) / (2 * rp)
    ri = isco(a); E, L = EL(ri, a); rLR = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    lr = light_ring(a); lam = -lr.imag
    r = np.linspace(ri * 0.999, rp * 1.0005, 400001)
    Om, b, dt, dr = quantities(r, a, E, L)
    wG = m * (Om - b * OmH) / (1 - b) + 2j * kap * b / (1 - b)
    t = np.concatenate([[0], np.cumsum(0.5 * (dt[1:] / dr[1:] + dt[:-1] / dr[:-1]) * np.diff(r))])
    rs = r + 2 / (rp - rm) * (rp * np.log(r - rp) - rm * np.log(r - rm))
    u = t - rs; k = np.argmin(abs(r - rLR)); u = u - u[k]
    sel = (u > -3) & (u < 3)
    pI = np.polyfit(u[sel], -wG.imag[sel], 1); pR = np.polyfit(u[sel], wG.real[sel], 1)
    be, ga = pI[1] / lam, pI[0]
    ReAt = [np.interp(x, u, wG.real) / lr.real for x in (-10, 0, 5)]
    print(f"{a:.2f} | {be:.3f} | {ga:.4f} | {pR[0]:+.4f} | {-be*lam/ga:6.1f} | {1/np.sqrt(ga):5.1f} | "
          + " ".join(f"{v:.2f}" for v in ReAt) + f" | {nrb[a]}")
