# The PP for two black holes: BOB, Oshita et al., and the light ring

Companion to `notes_pp_gaussian.md` (derivation) and `notes_pp_literature.md` (references). Scripts:
- `9_bob_test.py` → `figs/9_bob_test.pdf`, `results/9_bob_test.npz`, `logs/9_bob_test.log`;
- `notes_scripts/` (`plunge.py`, `bob_ablation.py`, `bob_own_omega0.py`, `freq_gap.py`, `sech_test.py`); run from `direct_waves_modelling` with `PYTHONPATH=.`.

## 0. Summary

1. **BOB reproduces the PP constants and their spin trend, run by run.** On the news (the quantity BOB models), QNMs + PP^(1) fitted to BOB gives:
   - s\*(χ) and σ(χ) correlating with NR at +0.93 and +0.91;
   - close agreement for χ ≳ 0.6.

   This corrects what I said earlier tonight ("BOB predicts the opposite trend"). That came from a toy with a fixed frequency sweep.
2. **The spin trend comes from the frequency sweep, not the ergoregion.**
   - With no sweep, the PP broadens with spin, following 1/|Im ω₂₂₀|. With a fixed sweep it is roughly flat.
   - Only BOB's spin-dependent sweep, from the merger frequency Ω₀ up to Ω_QNM, narrows it.
   - In NR, the PP width tracks the measured gap between ω₂₂₀ and the frequency at the peak. That gap is set by the *binary*. At fixed χ it also depends on mass ratio, and the PP width follows it.
3. **Oshita et al.'s source-driven frequency, linearised at the light-ring crossing of a test-particle plunge, gives β ≈ 0.70 and γ ≈ 0.0084 for χ ≤ 0.5.** NR gives 0.72–0.77 and 0.0068–0.0083. Two caveats (§2.3): the formula's horizon-derived factors are applied at the light ring, and "strain peak = light-ring crossing" is assumed, not derived.
4. **Unified reading.** PP^(1) is the first-order Taylor expansion of the source-tracking part of the signal, i.e. everything except the QNMs at their final constant amplitudes. The light ring sets where and when that part switches off. Horizon quantities enter only through the redshift of a point particle's clock, and their late-time imprint cancels.
5. **Two black holes.** The "source" is the rotating quadrupole of the merging binary, with no particle. Its rotation rate when it reaches the remnant's light ring is set by the binary, and at high χ_f it falls well short of the remnant's light-ring frequency. The signal has to spin up within about one damping time, so a constant-frequency PP stays in phase for less time. Hence the narrower, later PP at high spin and at low q. This is the two-body signature; a test particle co-rotates with the hole's frame dragging and does not show it.
6. **Confirmed run by run (§1.5).** Give BOB each run's own merger frequency, read from the NR news frequency at its peak (a diagnostic, not a prediction from the binary's parameters). For χ ≥ 0.5 it then accounts for the run-to-run scatter in σ and s\* at fixed spin (within-bin correlations 0.7–0.97), including the mass-ratio trend. It fails at χ < 0.4, where BOB's early-time news is too inaccurate.

---

## 1. The BOB test (`9_bob_test.py`)

**BOB, as in arXiv:2610.25176 (Sec. III A and App. C):**
- news N = sech[(t − t_p)/τ] e^{−im∫Ω}, with τ = −1/Im ω₂₂₀;
- Ω = (Ω_QNM + Ω₀)/2 + (Ω_QNM − Ω₀) tanh[(t − t_p)/τ]/2;
- Ω₀ = 0.148 + 0.0247χ + 0.0385χ³.

**Strain** is h = −∫ₜ^∞ N dt′, so that h → 0 after the ringdown.

**Each run's BOB waveform is calibrated alone**, with the same five QNMs, windows t₀ ∈ {−15, −10, −5, 0} and cost as `0_calibration.py`. Both are fitted to 10⁻⁸ in residual fraction, against about 10⁻³ for QNMs alone.

### 1.1 News, news-peak clock (the clean comparison)

Medians per spin bin:

| χ | NR (α, β, γ) | BOB (α, β, γ) | NR s\*, σ [M] | BOB s\*, σ [M] | 1/\|Im ω₂₂₀\| |
|---|---|---|---|---|---|
| 0.11 | 0.903, 0.898, 0.0054 | 0.893, 0.916, 0.0079 | −31.7, 13.6 | −22.4, 11.3 | 11.3 |
| 0.33 | 0.886, 0.900, 0.0056 | 0.882, 0.925, 0.0083 | −30.4, 13.3 | −21.1, 11.0 | 11.4 |
| 0.50 | 0.875, 0.926, 0.0063 | 0.877, 0.940, 0.0089 | −27.4, 12.6 | −19.7, 10.6 | 11.7 |
| 0.62 | 0.873, 0.961, 0.0078 | 0.872, 0.955, 0.0093 | −22.2, 11.3 | −18.5, 10.4 | 12.0 |
| 0.72 | 0.871, 0.981, 0.0092 | 0.872, 0.973, 0.0097 | −18.7, 10.4 | −17.3, 10.2 | 12.5 |
| 0.86 | 0.881, 1.152, 0.0124 | 0.877, 1.076, 0.0116 | −13.7, 9.0 | −13.8, 9.3 | 14.3 |

Across all runs, NR against BOB correlates at +0.93 for s\* and +0.91 for σ.

**Where they differ:**
- **α and β agree everywhere.** α differs by at most 0.01. β differs by at most 0.03 up to χ = 0.72, and by 0.08 at χ = 0.86.
- **At low spin NR's PP is broader and earlier.** BOB's news is accurate only from about 5 M before the news peak. At s_n = −15 M, BOB has |N| = 0.50 against NR's 0.72 (χ = 0.2), and that pre-peak region is exactly where the PP lives. So NR has more early, broad, source-driven signal than BOB's sech allows.
- **What the agreement implies.** For χ ≳ 0.6 the constants agree even though BOB is wrong over most of the pre-peak part of the windows. So s\* and σ are set by the few M around the peak (the envelope's curvature plus the frequency sweep), not by the amplitude far before the peak. When NR has much more early amplitude than a sech, as at low spin, the PP absorbs it and broadens.

### 1.2 Strain, strain-peak clock (anchor confound)

BOB's strain peaks 2.8 M before its news peak (median), against 6.9 M in NR. So BOB's s = 0 is about 4 M away from NR's. This shifts s\* by about 4 M and β by γδ/λ ≈ 0.25–0.3. It accounts for most of the strain-clock mismatch at high spin (BOB s\* = −9.0 against NR −3.6; β 0.89 against 0.37).

The strain-clock trend still agrees: correlation +0.91 for s\*. σ narrows from 9.9 to 8.2 M in BOB, against 11.9 to 8.1 M in NR. Use §1.1 for claims.

### 1.3 Ablation: the sweep causes the trend (`bob_ablation.py`, news clock)

| χ | BOB (Ω₀ fit): s\*, σ | no sweep: s\*, σ | sweep fixed at 0.7 Ω_QNM: s\*, σ | sweep fixed at 0.06: s\*, σ |
|---|---|---|---|---|
| 0.11 | −22.4, 11.3 | −25.5, 11.7 | −21.1, 10.9 | −21.0, 10.8 |
| 0.50 | −19.7, 10.6 | −23.3, 11.9 | −19.5, 10.6 | −20.3, 10.8 |
| 0.72 | −17.3, 10.2 | −23.2, 12.2 | −18.9, 10.8 | −20.0, 11.0 |
| 0.86 | −13.8, 9.3 | −24.6, 13.3 | −16.7, 10.5 | −20.7, 11.9 |
| 0.95 | −10.5, 8.4 | −29.9, 16.8 | −14.2, 10.3 | −22.2, 13.9 |

The sweep Ω_QNM − Ω₀ grows from 0.043 to 0.168 between χ = 0.11 and 0.95.

**Summary of the BOB family.** Over all 28 ablation runs, γ ≈ 0.96 |Im ω₂₂₀|² + 0.108 (m ΔΩ)² to 8% rms, where mΔΩ is the full sweep. The width is set by two things:
- the light-ring damping time;
- how far the frequency must move while the envelope is near its peak.

**On NR news**, plugging in each run's measured gap (ω₂₂₀ − ω at the news peak; the gap at the peak is half the full sweep):
- the formula correlates with NR γ at +0.92 (|Im ω₂₂₀|² alone: −0.91);
- the normalisation is off by a factor of 0.69, because NR's PP is broader.

This is evidence for the mechanism, not a model.

### 1.4 Mass ratio at fixed spin: the two-body signature

Partial correlations within each spin bin (controlling for χ):

| χ bin | q range | corr(gap, ln q) | corr(σ_news, ln q) | corr(s\*_news, ln q) |
|---|---|---|---|---|
| 0.11 | 2–15 | −0.94 | −0.23 | +0.31 |
| 0.33 | 3–9 | −0.88 | +0.14 | −0.09 |
| 0.50 | 1–11 | −0.96 | +0.86 | −0.85 |
| 0.62 | 1–14 | −0.97 | +0.87 | −0.88 |
| 0.72 | 1–8 | −0.95 | +0.93 | −0.94 |
| 0.86 | 1–10 | −0.79 | +0.71 | −0.72 |

At fixed remnant spin, more unequal binaries merge closer to the remnant's ringdown frequency (smaller gap). For χ ≥ 0.5 their PP is then broader and earlier, as the sweep mechanism predicts. The q trend was hidden in Fig. 7 because q and χ are mixed across bins. Fig. 7 also uses the strain, where this within-bin test gives mixed signs; the q result holds on the news.

BOB has no q dependence (Ω₀ depends on χ only). It captures the χ part of the trend but not this.

**Caveat:** on the strain clock, the same within-bin test gives mixed signs, because the strain-peak frequency is a noisier measure of the gap. So the q result rests on the news fits.

### 1.5 BOB with each run's own merger frequency (`bob_own_omega0.py`)

**Setup:** Ω₀ = 2Ω_NR(news peak) − Ω_QNM, since BOB has Ω(t_p) = (Ω_QNM + Ω₀)/2. The median is 0.94 of BOB's fitted Ω₀(χ).

**Over all runs**, NR against BOB correlates at +0.96 for s\* and +0.95 for σ (with BOB's fitted Ω₀: +0.93 and +0.91). Within spin bins, controlling for χ:

| χ bin | corr(NR, BOB) σ | corr(NR, BOB) s\* | corr(BOB σ, ln q) | median σ: NR, BOB |
|---|---|---|---|---|
| 0.11 | −0.37 | −0.43 | +0.85 | 13.6, 11.1 |
| 0.33 | +0.37 | +0.31 | +0.84 | 13.3, 10.7 |
| 0.50 | +0.72 | +0.71 | +0.74 | 12.6, 10.4 |
| 0.62 | +0.93 | +0.92 | +0.96 | 11.3, 10.0 |
| 0.72 | +0.91 | +0.97 | +0.88 | 10.4, 9.7 |
| 0.86 | +0.87 | +0.81 | +0.58 | 9.0, 8.7 |

- **χ ≥ 0.5:** the run-to-run scatter at fixed spin, including its mass-ratio trend, is explained by one number per run: the merger frequency, through the light-ring sweep. Ω₀ is read off the same NR news whose PP is fitted. So this shows the sweep *sets* the width; it does not predict the width from the binary's parameters.
- **χ < 0.4:** NR's PP is about 2.5 M broader than BOB's and the within-bin prediction fails. This is the regime where BOB's early-time news is poor, and where runs are dominated by q ≳ 3.

## 2. One framework for Oshita, BOB and the PP

### 2.1 The decomposition

Following Ma (arXiv:2604.08680) for a source in a black-hole background:

$$\psi(u) = \sum_n C_n(u)\, e^{-i\omega_n u} \;+\; P(u) \;+\; \text{tail}.$$

- **P(u)** is the prompt response, from the ω = 0 pole and branch cut of the Green's function.
- **C_n(u)** are *dynamically excited* QNM amplitudes. They change while the source moves and settle to constants C_n(∞) once it has crossed the barrier.
- **Both pieces track the source's phase**, and both stop changing as the source passes the barrier. In Ma's Schwarzschild radial-infall example, the prompt window closes at r ≈ 2.56 M, between the light ring (3 M) and the horizon.

**Our fits use constant QNM amplitudes**, so everything else is pushed into the PP:

$$\mathrm{PP}(u) \;\leftrightarrow\; N(u) \equiv P(u) + \sum_n \big[C_n(u) - C_n(\infty)\big] e^{-i\omega_n u},$$

i.e. the **source-tracking part** of the signal. It has the source's phase, grows as the source approaches the barrier, and switches off as the source crosses it.

### 2.2 Three descriptions of N(u)

| | Oshita et al. (test particle, saddle point) | BOB (null congruence off the light ring) | PP^(1) (this work) |
|---|---|---|---|
| Phase | e^{−i∫ω_G du}, ω_G = m(Ω − bΩ_H)/(1 − b) + 2iκb/(1 − b) | e^{−im∫Ω_BOB}, Ω_BOB rising from Ω₀ to Ω_QNM by tanh | e^{−iα mΩ_LR s} (constant) |
| Envelope | e^{−∫ĝ du} × screening factor × 1/(1 − b) | sech[(t − t_p)/τ] | exp(−βλs − γs²/2) |
| What sets the time scale | source velocity b(u); κ and Ω_H through redshift | Lyapunov exponent: τ = 1/\|Im ω₂₂₀\| ≈ 2/λ | γ (global) |
| Time origin | light-ring crossing (assumed to be the strain peak) | news peak t_p | strain peak |
| After the origin | ω_G → horizon mode, which is screened and cancels | sech = 2Σ(−1)ⁿe^{−(2n+1)t/τ}: an eikonal overtone sum with fixed amplitudes | the QNMs take over; PP decays as a Gaussian |

- **BOB.** BOB's sech is exactly a sum of overtones with fixed amplitudes after t_p, i.e. the free QNMs. Before t_p that sum diverges, and what remains is N(u). So BOB *is* free QNMs + N(u), with N(u) given in closed form.
- **Oshita et al.** Their direct wave is the saddle-point estimate of N(u).
- **PP^(1).** Linearising either one in time about the switch-off epoch gives PP^(1):
  - the frequency is held at its window average, α mΩ_LR;
  - the switch-off is a decay rate rising linearly in time (ω^(1) = −iγ).

### 2.3 Oshita's frequency at the light-ring crossing (`plunge.py`)

**Setup:** an equatorial prograde geodesic plunge from the Kerr ISCO, with b = dr\*/dt and u = t − r\*. ω_G is linearised over u ∈ [−3, 3] M about the light-ring crossing:

| χ | β_eff = decay/λ | γ_eff [M⁻²] | d Re ω_G/du | s\* = −β_eff λ/γ_eff | σ = γ_eff^{−1/2} | NR bin: β, γ, s\*, σ |
|---|---|---|---|---|---|---|
| 0.10 | 0.686 | 0.0085 | −0.0041 | −15.6 | 10.9 | 0.767, 0.0068, −21.6, 12.1 |
| 0.33 | 0.693 | 0.0085 | −0.0027 | −15.5 | 10.8 | 0.739, 0.0071, −19.8, 11.9 |
| 0.50 | 0.699 | 0.0083 | −0.0016 | −15.7 | 11.0 | 0.723, 0.0083, −16.2, 11.0 |
| 0.69 | 0.710 | 0.0074 | −0.0003 | −16.8 | 11.6 | 0.645, 0.0112, −9.9, 9.5 (χ = 0.72 bin) |
| 0.86 | 0.734 | 0.0052 | +0.0006 | −21.1 | 13.9 | 0.356, 0.0166, −3.2, 7.8 |

**Agreement up to χ = 0.5:**
- **All four constants match without fitting.** β, γ, s\* and σ of a light-ring-anchored, linearised Oshita frequency are close to the NR calibration.
- **Only the damping drifts.** Re ω_G is nearly constant at the crossing, so the frequency barely changes; that is why ω^(1) is imaginary.

**Caveats:**
- κ and Ω_H enter ω_G through the near-horizon form of the ingoing solution, applied out at the light ring. This is the "hybrid prescription" of Nakamoto, Oshita & Takeda.
- Placing s = 0 at the light-ring crossing is Oshita et al.'s assumption.
- Re ω_G/mΩ_LR runs from 0.56 to 0.88 with spin, whereas our α is flat at about 0.86.
- **Above χ ≈ 0.6 the test particle goes the other way to NR:** σ broadens. This matches EMRIs, where at high spin the (2,2) peak becomes very flat and ω₂₂ ≈ 2Ω_orb throughout, so there is no sweep (Taracchini et al. 2014).

## 3. Why the light ring and not the horizon

1. **Where switch-off happens.** Masking the source inside the prograde light ring removes Oshita et al.'s direct wave. Sources more than about 2/κ inside the barrier (in r\*) are screened. Ma's prompt window closes just inside the light ring.
2. **The horizon-mode content cancels.**
   - Kubota, Manita, Motohashi & Watarai (arXiv:2609.07326) find that each source-induced horizon-mode pole is cancelled by Matsubara zeros (Kerr).
   - Nakamoto et al. show the cancellation holds to all orders.
   - Kuntz & Della Rocca (arXiv:2606.07173) show all redshift modes vanish for Schwarzschild, by causality.
   - Ma & Wang (arXiv:2607.06677) dissent: they argue a collective direct wave survives and is controlled by near-horizon dynamics. This is the open counterpoint.
3. **What κ and Ω_H actually do in ω_G.** They convert the falling source's clock into retarded time: redshift (b → −1) and frame dragging. They describe *how the source's signal is redshifted*, not *where it is emitted*. Their asymptotic value, the horizon mode, is the part that cancels. Evaluated at the light-ring crossing, the same formula gives light-ring-scale numbers (§2.3).
4. **BOB needs no horizon input.** Built from the light ring alone, it reproduces the NR trend with spin (§1). This adds to the evidence in arXiv:2610.25176 that the non-QNM component follows the light ring rather than the horizon.

**So the right anchor is:** remnant light-ring quantities set the scales (frequency ~ mΩ_LR, damping ~ λ, width ~ 1/|Im ω₂₂₀| ≈ 2/λ). The horizon enters only through kinematics that are invisible at late times.

## 4. Two black holes: what replaces the particle

**The backwards view (as in BOB).** Write the spacetime as the remnant Kerr plus an effective source, which carries the second hole and every nonlinearity. Outside the remnant's barrier, propagation is linear in the remnant background. This is why the close-limit approximation works and why the ringdown can start about 15 M before the peak. Inside the barrier, whatever the source does is screened.

**The source is a rotating quadrupole, not a particle.**
- Its rotation rate is the "implicit rotating source" frequency of Baker et al. (2008) and Kelly et al. (2011), the ancestor of BOB's Ω(t).
- It is physically carried by the deformation of the merging horizons. Dynamical-horizon quadrupole moments track the news at null infinity (Gupta et al. 2018; Prasad et al. 2020, 2022).

**What differs from a test particle.**

| χ | NR: Ω at strain peak / Ω_LR | BOB: Ω₀/Ω_LR | Ω_QNM/Ω_LR | test particle: orbital Ω at light-ring crossing / Ω_LR |
|---|---|---|---|---|
| 0.11 | 0.69 | 0.75 | 0.97 | 0.72 |
| 0.50 | 0.65 | 0.68 | 0.95 | 0.79 |
| 0.72 | 0.61 | 0.63 | 0.95 | 0.85 |
| 0.86 | 0.58 | 0.58 | 0.95 | 0.90 |

- **Test particle.** The particle has been co-rotating with the hole's own frame dragging all along. At the light ring it already moves at 0.9 Ω_LR for high spin, so little sweep is needed.
- **Binary.** The remnant's frame dragging does not exist until the merger forms it. The quadrupole reaches the barrier rotating at the binary's frequency, which falls from 0.69 to 0.58 Ω_LR as χ_f rises. It must then spin up to Ω_QNM within about τ.
- **Unequal masses.** At fixed χ_f, more unequal binaries have a smaller gap (§1.4), as expected if they are more test-particle-like.
- **Caveat on the comparison.** The NR column is at the strain peak and the test-particle column is at the light-ring crossing. For EMRIs at high spin these are different events (the peak moves earlier), so the comparison is indicative. The like-for-like check is to fit PP^(1) to a Teukolsky plunge waveform.

**Interpretation for a binary.** The PP is the light-ring-filtered radiation from the merging binary's rotating quadrupole while its rotation rate is still catching up with the remnant's light-ring frequency.
- **The envelope is two effects multiplied:**
  - the rise, as the deformation brightens on approaching the barrier;
  - the switch-off, as it crosses the barrier and is screened or absorbed on the light-ring time scale.

  Expanded to second order in time, the product is the Gaussian.
- **Why α < 1:** α mΩ_LR is the window-average of a frequency that is still rising, which is why it sits below the QNM value.
- **Why the width shrinks:** the larger the frequency gap between binary and remnant (high χ_f, q → 1), the shorter the time a single frequency can follow the signal, so the narrower and later the PP.

**An alternative mapping: EOB.** EOB maps the binary to an effective particle in a *deformed* Kerr metric and attaches the ringdown at the effective light ring (Buonanno & Damour 2000). Its effective particle's frequency at that light ring plays the role of Ω₀. This is the one existing formalism in which "a particle reaching the light ring at a frequency below the remnant's" is literal.

## 5. Consequences for the model

1. **The universal constants are justified at the level of scales.**
   - Frequency is set by the light ring.
   - Damping at the time origin is about 0.7λ: test particle 0.69–0.73, NR 0.65–0.77 below χ = 0.8.
   - Width is close to 1/|Im ω₂₂₀| when there is no sweep.

   No horizon input is needed.
2. **The remaining spin (and q) dependence comes from a binary quantity**: the merger frequency, Ω₀ or the frequency at the peak.
   - This answers the earlier ISCO/ergoregion question: no reparametrisation in *remnant* Kerr quantities can remove it. The χ ≈ 0.707 match with the ergoregion is a coincidence.
   - The two ways to build it in both have costs:
     - (a) import BOB's NR-fitted Ω₀(χ) to set σ, which is an NR-trained surrogate of the kind you want to avoid;
     - (b) treat s\* and σ as free parameters with priors (from the corner plots) when fitting GW data.

   Keeping the global constants and treating the spread as a systematic is the option most consistent with "simple and universal". This is a choice for you, not a recommendation from me.
3. **Hypothesis, not tested: the Fig. 5 ledge.** Because the true frequency is sweeping, a fixed α is right only on average across windows. The −15 M window prefers α ≈ 0.9 in the corner plots, and the news-calibrated constants (α = 0.885) flatten the ledge. The diagnostic is to free a real part of ω^(1) and see whether the ledge goes away. That is a check, not a proposed term.

## 6. Open tests, cheapest first

1. **Common clock for the strain BOB test.** Shift BOB's s by NR's measured offset between news peak and strain peak, and refit. This removes the anchor confound in §1.2.
2. *(Done, §1.5: confirmed for χ ≥ 0.5.)* The low-spin offset remains. One option is a BOB-like envelope with a broader early-time rise, fitted at q ≳ 3, to see what makes NR's PP 2.5 M wider there.
3. **Teukolsky plunges at χ = 0.5 and 0.86.** For example from Ma's or Taracchini et al.'s codes. Fit PP^(1) to test whether the test-particle PP broadens with spin, as §2.3 and BOB with no sweep predict. That would settle "two-body versus ergoregion" directly.
4. **Ma & Wang (arXiv:2607.06677) versus the cancellation papers.** If a collective near-horizon direct wave survives, it should appear *after* the light-ring switch-off. Our post-peak PP and (2,2,1) degeneracy limits how well NR can test this.

## References (new here; others in `notes_pp_literature.md`)

- S. Ma, *Prompt response from plunging sources in Schwarzschild spacetime*, arXiv:2604.08680
- S. Ma, H.-Y. Wang, *Foundations of direct waves in Schwarzschild ringdown*, arXiv:2607.06677
- K. Kubota, Y. Manita, H. Motohashi, D. Watarai, *Exact cancellation of horizon modes in Kerr ringdown*, arXiv:2609.07326
- A. Kuntz, M. Della Rocca, *Vanishing of all redshift modes in Schwarzschild ringdown*, arXiv:2606.07173
- M. Della Rocca et al., *Quasinormal ringing of Kerr black holes III: excitation coefficients for equatorial inspirals from the ISCO*, arXiv:2512.07959
- A. Taracchini, A. Buonanno, G. Khanna, S. A. Hughes, *Small mass plunging into a Kerr black hole*, PRD 90, 084025 (2014), arXiv:1404.1819
- J. G. Baker et al., *Mergers of non-spinning black-hole binaries: gravitational radiation characteristics*, PRD 78, 044046 (2008); B. J. Kelly et al., PRD 84, 084009 (2011), arXiv:1107.1181
- V. Prasad, A. Gupta, S. Bose, B. Krishnan, *Generalized source multipole moments of dynamical horizons in binary black hole mergers*, arXiv:2109.01193 (and PRL 125, 121101 (2020))
- T. Assumpção, V. Cardoso, A. Ishibashi, M. Richartz, M. Zilhão, *Black hole binaries: ergoregions, photon surfaces, wave scattering, and quasinormal modes*, PRD 98, 064036 (2018), arXiv:1806.07909
- A. Buonanno, T. Damour, PRD 62, 064015 (2000); R. H. Price, J. Pullin, PRL 72, 3297 (1994)
