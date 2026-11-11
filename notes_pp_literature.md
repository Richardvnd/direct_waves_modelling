# Why a Gaussian? Physical motivation for the PP from the literature

Headline: the **functional form** (a time-dependent complex frequency, integrated) and the **width** (σ ≈ 1/|Im ω₂₂₀|) follow from the light-ring / null-congruence picture behind BOB, and a synthetic test shows a QNM+PP decomposition of a pure BOB envelope reproduces the calibrated constants, **including the early peak s\* ≈ −20 M**. **Correction (later the same night):** an earlier version of this note said BOB predicts the *opposite* spin trend to NR. That came from a toy with a fixed frequency sweep. With BOB's own spin-dependent sweep, BOB reproduces the high-spin narrowing (`9_bob_test.py`; see `notes_pp_theory.md`). §5 and the suggested paragraph have been rewritten.

Notation as in `notes_pp_gaussian.md`: s = (t − t_peak)/M, λ = Lyapunov exponent of the prograde light ring (`core.light_ring`, full exponent, λ ≈ 0.192 at χ = 0), M ω_PP(s) = α mΩ_LR − iβλ − iγs.

---

## 1. Oshita, Ma, Chen & Yang (arXiv:2509.09165): same ansatz, different anchor

Their direct wave is a saddle-point evaluation of the Teukolsky response to a plunging particle:

$$\text{DW}(u) \sim \big(\hat D\,\tilde Z\big)_{\omega_G}\,\frac{e^{-i\int^u \omega_G\,du'}}{1+\beta_v},\qquad
\omega_G(t) = m\hat\Omega(t) - i\hat g(t),\quad
\hat\Omega = \frac{\beta_v\Omega_H+\Omega}{1+\beta_v},\quad \hat g = \frac{2\beta_v\kappa}{1+\beta_v},$$

with β_v the particle's inward velocity in tortoise coordinates (Nakamoto, Oshita & Takeda, arXiv:2609.11908, Eq. 27, write the same thing with the opposite sign of β_v).

- **PP^(1) is the first-order Taylor expansion of exactly this object**: exp[−i∫ω(s)ds] with ω(s) ≈ ω^(0) + ω^(1)s. Integrating a linear complex frequency gives the Gaussian (`notes_pp_gaussian.md` §2). So the Gaussian is not an ad hoc envelope; it is the leading behaviour of any source-driven, slowly evolving complex frequency about the time it matters most.
- Their decay rate ĝ grows monotonically as the source accelerates inwards (0 → κ). A decay rate that rises linearly in time is what ω^(1) = −iγ encodes.
- Their frequency anchors are horizon quantities (Ω_H, κ); ours are light-ring quantities (Ω_LR, λ). Their own paper supports the light ring as the source region: **masking the source inside the prograde light ring almost completely suppresses the direct wave.** Nakamoto et al. also show the apparent horizon-mode poles **cancel to all orders** in a near-horizon expansion. Both support the light-ring anchor (as argued in Dyer et al., arXiv:2610.25176).
- Their observation that the DW becomes "mode-like" near mΩ_H for **χ ≳ 0.7** is stated as an empirical trend. Note that 0.707 is where the prograde light ring enters the ergoregion (Nakamoto et al., Fig. 2), and it is also where our s\*, σ trend steepens (bins χ = 0.72 → 0.86). This now looks like a coincidence: the narrowing is driven by the frequency sweep from the merger frequency to the remnant's QNM frequency, not by the ergoregion (`notes_pp_theory.md` §3).

## 2. Light-ring / eikonal correspondence (the baseline for ω^(0))

Goebel (1972), Mashhoon (1985), Cardoso, Miranda, Berti, Witek & Zanchin (arXiv:0812.1806), Yang et al. (arXiv:1207.4253; Kerr):

$$\omega_{\ell m n} \approx m\Omega_{\rm LR} - i\,(n+\tfrac12)\,\lambda .$$

- This is why ω^(0) is written as α mΩ_LR − iβλ: the PP is a light-ring object with O(1) coefficients.
- Numbers: α mΩ_LR / Re ω₂₂₀ ≈ 0.90 for every spin bin (0.893 to 0.917). So the PP oscillates about 10% below the (2,2,0) frequency, at a spin-independent fraction. That fits a source still approaching the light ring, or BOB's frequency rising towards the QNM value (§3).
- β ≈ 0.73 gives a decay rate at the strain peak of 0.73λ, compared with λ/2 for the n = 0 mode.

## 3. BOB (McWilliams, arXiv:1810.00040; Kankani & McWilliams, arXiv:2603.15474): the strongest motivation

BOB models the radiation as a congruence of null geodesics perturbed off the light ring. The geometric-optics transport equation gives

$$|\psi_4|\ (\text{or news}) = A_p\,\mathrm{sech}\big[\gamma_B (t-t_p)\big],\qquad \gamma_B = \text{Lyapunov exponent} \simeq |\mathrm{Im}\,\omega_{220}| \simeq \lambda/2 .$$

Kankani & McWilliams derive the same sech from a Pöschl–Teller barrier and argue that BOB *is* the direct wave near the peak.

Two exact identities make the connection to the PP:

1. **Gaussian at the peak.** ln sech(x) = −x²/2 + x⁴/12 − …, so near t_p the BOB envelope is a Gaussian with σ = 1/γ_B, i.e. **γ ≈ γ_B² = (Im ω₂₂₀)²**.
   - Numbers: (Im ω₂₂₀)² = 0.0079 at χ = 0.1, against the global γ = 0.00778. Likewise 1/|Im ω₂₂₀| = 11.3 M, against the global σ = 11.3 M.
2. **The sech is an eikonal overtone sum that only converges after the peak.**
   - sech(x) = 2 Σₙ (−1)ⁿ e^{−(2n+1)x} for x > 0, and e^{−(2n+1)γ_B t} is exactly the eikonal ladder Im ω_n = (n+½)λ.
   - So after t_p the BOB envelope *is* a QNM sum. Before t_p the series diverges, and what is left is a smooth, peaked, non-QNM bump.
   - This gives a concrete definition of the PP: **the part of the light-ring signal that precedes the convergence time of the overtone expansion**. This is the classic QNM-completeness statement (Ching et al. 1995; Andersson 1997; Nollert & Price 1999; Szpak 2004; Ansorg & Macedo 2016).

### Test: does QNMs + PP^(1) on a pure BOB signal reproduce our constants?

Script: `notes_scripts/sech_test.py`.
- **Signal:** a noiseless h = sech[|Im ω₂₂₀|(s − s_p)] e^{−iφ(s)}. The frequency is either constant at Re ω₂₂₀, or rises by tanh from 0.8 Re ω₂₂₀ to Re ω₂₂₀ (a BOB-like chirp).
- **Fit:** calibrated with `0_calibration.calibrate`, using the same five fixed QNMs and t₀ ∈ {−15, −10, −5, 0}.

| χ | s_p | chirp | α | β | γ | s\* [M] | σ [M] | 1/\|Im ω₂₂₀\| |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 0 | no | 0.949 | 0.874 | 0.0060 | −27.9 | 12.9 | 11.3 |
| 0.10 | 0 | yes | 0.895 | 0.913 | 0.0077 | −22.9 | 11.4 | 11.3 |
| 0.50 | 0 | no | 0.941 | 0.892 | 0.0071 | −23.4 | 11.9 | 11.7 |
| 0.50 | 0 | yes | 0.892 | 0.927 | 0.0080 | −21.5 | 11.2 | 11.7 |
| 0.50 | −5 | yes | 0.899 | 1.145 | 0.0081 | −26.2 | 11.1 | 11.7 |
| 0.86 | 0 | no | 0.947 | 0.937 | 0.0056 | −24.7 | 13.3 | 14.2 |
| 0.86 | 0 | yes | 0.905 | 0.993 | 0.0073 | −20.1 | 11.7 | 14.2 |
| **NR global** | | | **0.858** | **0.733** | **0.0078** | **≈ −17** | **11.3** | |
| **NR bin 0.86** | | | 0.873 | 0.356 | 0.0166 | −3.2 | 7.8 | |

How to read the table:
- **QNMs + PP^(1) fits a BOB envelope to 10⁻⁸ in residual fraction, compared with 10⁻⁴ for QNMs alone.**
- **The recovered constants land on the NR ones without any tuning.**
  - γ ≈ 0.006 to 0.008; σ ≈ 11 to 13 M.
  - **s\* ≈ −20 to −28 M:** the early PP peak is *what a QNM + Gaussian split of a light-ring sech produces*. It is not a separate physical event 20 M before merger.
  - α ≈ 0.9 to 0.95. The chirp brings α down towards NR's 0.86, i.e. α encodes the frequency still rising into the peak.
- β comes out higher than NR (0.9 to 1.1 against 0.73). β is tied to the anchor time (§4 of `notes_pp_gaussian.md`), so this partly reflects where s = 0 sits relative to the ψ₄/news peak.

## 4. Time-dependent backgrounds (the Taylor-in-s structure)

- Redondo-Yuste, Pereñiguez & Cardoso (arXiv:2312.04633): in Vaidya backgrounds, accretion imprints time-dependent QNM frequencies and amplitudes.
- Yoo, Kimura, Ishibashi & Ohashi (arXiv:2510.25062): an adiabatic Penrose limit along the evolving light ring gives time-dependent orbital frequency and Lyapunov exponent. I have only read the abstract.
- Together these motivate writing ω(s) as a Taylor series whose coefficients are light-ring quantities of the remnant. Our fits say only the damping drifts appreciably (ω^(1) is imaginary).

## 5. The high-spin narrowing (superseded: see `notes_pp_theory.md`)

- The toy tests in §3 use a fixed sweep: either no chirp, or a sweep of 20% of Re ω₂₂₀ for every spin. In these toys the PP broadens with spin, following 1/|Im ω₂₂₀|. That was wrongly read as "BOB predicts the opposite trend".
- The real BOB waveform has Ω₀(χ) (Eq. C4 of arXiv:2610.25176), so the sweep from Ω₀ to Ω_QNM widens with spin. Calibrating QNMs + PP^(1) on BOB news, run by run, reproduces NR's s\*(χ) and σ(χ): correlation with NR is +0.93 for s\* and +0.91 for σ, and the values agree closely for χ ≳ 0.6.
- An ablation, holding the sweep fixed, removes the narrowing. So the narrowing comes from the frequency sweep, not the ergoregion.
- At low spin NR's PP is broader and earlier than BOB's (news clock: σ 13.6 against 11.3 M). BOB's news is inaccurate more than about 5 M before the news peak.

## Suggested lines for the paper

> The PP^(1) model is the first-order Taylor expansion of a source-driven complex frequency, as in the saddle-point direct wave of Oshita et al., but anchored to the prograde light ring rather than the horizon. Fitting QNMs + PP^(1) to the light-ring-based BOB waveform recovers our NR constants and their spin dependence. The Gaussian width combines the light-ring damping time (σ ≈ 1/|Im ω₂₂₀| with no frequency sweep) with the sweep from the merger frequency up to the remnant's QNM frequency, which grows with spin.

## References

- N. Oshita, S. Ma, Y. Chen, H. Yang, *Probing direct waves in black hole ringdowns*, arXiv:2509.09165
- N. Nakamoto, N. Oshita, H. Takeda, *Theoretical aspects of direct waves in Kerr black holes: pole-splitting method*, arXiv:2609.11908
- S. T. McWilliams, *Analytical black-hole binary merger waveforms*, PRL 122, 191102 (2019), arXiv:1810.00040
- A. Kankani, S. T. McWilliams, *Direct waves in black-hole binary mergers: insights from the Backwards One Body model*, arXiv:2603.15474
- V. Cardoso, A. S. Miranda, E. Berti, H. Witek, V. T. Zanchin, *Geodesic stability, Lyapunov exponents and quasinormal modes*, PRD 79, 064016 (2009), arXiv:0812.1806
- H. Yang et al., *Quasinormal-mode spectrum of Kerr black holes and its geometric interpretation*, PRD 86, 104006 (2012), arXiv:1207.4253
- C. J. Goebel, ApJ 172, L95 (1972); B. Mashhoon, PRD 31, 290 (1985)
- J. Redondo-Yuste, D. Pereñiguez, V. Cardoso, *Ringdown of a dynamical spacetime*, arXiv:2312.04633
- C.-M. Yoo et al., *Ringdown in Vaidya spacetimes: time-dependent frequencies, Penrose limit*, arXiv:2510.25062
- QNM completeness / convergence after a finite time: E. S. C. Ching et al., PRL 74, 4588 (1995); N. Andersson, PRD 55, 468 (1997); H.-P. Nollert, R. H. Price, J. Math. Phys. 40, 980 (1999); M. Ansorg, R. P. Macedo, PRD 93, 124016 (2016)
- R. Dyer, A. Kankani, G. A. Marks, S. T. McWilliams, C. J. Moore, arXiv:2610.25176; R. Dyer, A. K.-W. Chung, C. J. Moore, arXiv:2606.25021
