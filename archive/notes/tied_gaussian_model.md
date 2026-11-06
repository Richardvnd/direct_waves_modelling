# The tied Gaussian direct-wave model

The tied Gaussian is one extra term added to the (2,2) QNM sum:

$$
h(t) = \sum_{n} C_n\, e^{-i\omega_{22n}(s - s_0)} \;+\; A\, \exp\!\Big[-i\,\omega_p\,(s - s_0) \;-\; \tfrac12\,\dot\gamma\,(s^2 - s_0^2)\Big]
$$

with

- $s = (t - t_\mathrm{peak})/M_f$, time from the strain peak in remnant-mass units;
- $s_0 = (t_0 - t_\mathrm{peak})/M_f$, the start of the fit window;
- $\omega_p = 0.91\,\mathrm{Re}\,\omega_{220}(\chi_f) - 1.19\,i\,\gamma_{220}(\chi_f)$, where $\gamma_{220} = -\mathrm{Im}\,\omega_{220}$;
- $\dot\gamma = 0.008$, fixed.

The rest of this note builds that expression up from scratch.

---

## Step by step: where the squared term comes from

### Step 1. A single QNM has a constant complex frequency

A quasinormal mode is

$$
h_\mathrm{QNM}(s) = A\, e^{-i\omega (s - s_0)}, \qquad \omega = \omega_R - i\gamma ,
$$

with $\omega_R > 0$ the oscillation frequency and $\gamma > 0$ the damping rate. Splitting the exponent into its
imaginary and real parts:

$$
h_\mathrm{QNM}(s) = A\, \underbrace{e^{-i\omega_R (s - s_0)}}_{\text{oscillation}}\;
\underbrace{e^{-\gamma (s - s_0)}}_{\text{decay}} .
$$

So the real part of $\omega$ sets how fast the phase turns, and minus the imaginary part sets how fast the amplitude
decays. Both are constant: a QNM rings at one pitch and decays at one rate for ever.

### Step 2. Define the instantaneous frequency

For any complex signal $h(s)$, define its **instantaneous complex frequency** as

$$
\omega_\mathrm{eff}(s) \equiv i\, \frac{d \ln h}{ds} .
$$

Check it on the QNM: $\ln h_\mathrm{QNM} = \ln A - i\omega(s - s_0)$, so $d\ln h/ds = -i\omega$ and
$\omega_\mathrm{eff} = i \cdot (-i\omega) = \omega$. For a QNM it is the constant $\omega$, as it should be.

For a general signal, $\mathrm{Re}\,\omega_\mathrm{eff}(s)$ is the rate the phase is turning at time $s$, and
$-\mathrm{Im}\,\omega_\mathrm{eff}(s)$ is the rate the amplitude is decaying at time $s$. This is what Fig. 2 of
arXiv:2610.25176 plots for the direct wave.

### Step 3. Going backwards: from a frequency to a signal

Now suppose we know $\omega_\mathrm{eff}(s)$ and want $h(s)$. Rearranging the definition,

$$
\frac{d\ln h}{ds} = -i\,\omega_\mathrm{eff}(s)
\quad\Longrightarrow\quad
\ln h(s) = \ln h(s_0) - i \int_{s_0}^{s} \omega_\mathrm{eff}(s')\, ds' ,
$$

so

$$
\boxed{\;h(s) = A \exp\!\Big[-i \int_{s_0}^{s} \omega_\mathrm{eff}(s')\, ds'\Big], \qquad A = h(s_0).\;}
$$

The exponent is the **accumulated** phase and decay: the integral of the frequency, not the frequency times the
elapsed time. The two agree only when $\omega_\mathrm{eff}$ is constant, which is why the QNM looks like
"$\omega \times (s - s_0)$".

*Analogy.* A car's distance travelled is the integral of its speed. If the speed is constant, distance =
speed × time. If the car accelerates, $v(t) = v_0 + a t$, the distance is $v_0 t + \tfrac12 a t^2$, not
$v(t)\, t = v_0 t + a t^2$. Multiplying by the final speed over-counts, because the car was slower earlier on. The
direct-wave phase works in exactly the same way, with $\omega_\mathrm{eff}$ in place of the speed.

### Step 4. The direct wave's frequency changes linearly in time

The direct wave is not a QNM: its damping rate grows as the source falls in. Our model takes the simplest such
behaviour, a straight line in time:

$$
\omega_\mathrm{eff}(s) = \omega_p - i\,\dot\gamma\, s .
$$

Splitting into parts:

- real part, $\mathrm{Re}\,\omega_\mathrm{eff} = \mathrm{Re}\,\omega_p$: a **constant** oscillation frequency;
- damping rate, $-\mathrm{Im}\,\omega_\mathrm{eff} = \gamma_p + \dot\gamma\, s$, with $\gamma_p = -\mathrm{Im}\,\omega_p$:
  **rising linearly** at rate $\dot\gamma$.

$\omega_p$ is the frequency at the strain peak ($s = 0$). This is the first-order Taylor expansion of the direct
wave's frequency about the peak, with the small drift in the real part dropped (see
`notes/tied_gaussian_derivation.html`).

### Step 5. Do the integral

Insert Step 4 into the boxed formula of Step 3:

$$
\int_{s_0}^{s} \big(\omega_p - i\dot\gamma s'\big)\, ds'
= \omega_p (s - s_0) - \tfrac{i}{2}\,\dot\gamma\,(s^2 - s_0^2) .
$$

Multiply by $-i$ (using $-i \cdot -\tfrac{i}{2} = -\tfrac12$):

$$
-i\int_{s_0}^{s} \omega_\mathrm{eff}\, ds' = -i\,\omega_p (s - s_0) - \tfrac12\,\dot\gamma\,(s^2 - s_0^2) .
$$

So

$$
h_\mathrm{DW}(s) = A \exp\!\Big[-i\,\omega_p (s - s_0) - \tfrac12\,\dot\gamma\,(s^2 - s_0^2)\Big] ,
$$

which is the model. The squared term is the integral of the linearly rising damping rate, just as
$\tfrac12 a t^2$ is the integral of a linearly rising speed.

*Check.* Take $i\, d\ln h_\mathrm{DW}/ds$: $\ln h_\mathrm{DW} = \ln A - i\omega_p(s - s_0) - \tfrac12\dot\gamma(s^2 - s_0^2)$,
so $d\ln h_\mathrm{DW}/ds = -i\omega_p - \dot\gamma s$, and $i$ times that is $\omega_p - i\dot\gamma s$. ✓

### Step 6. Why not $A\, e^{-i\omega_\mathrm{eff}(s)(s - s_0)}$?

That is the "speed × time" mistake of Step 3. Its exponent is

$$
-i\,(\omega_p - i\dot\gamma s)(s - s_0) = -i\omega_p(s - s_0) - \dot\gamma\, s(s - s_0) ,
$$

and its instantaneous frequency is

$$
i\,\frac{d}{ds}\Big[-i\omega_p(s - s_0) - \dot\gamma(s^2 - s s_0)\Big] = \omega_p - i\dot\gamma\,(2s - s_0) .
$$

That is not the $\omega_\mathrm{eff}(s)$ we started from. It has two faults:

1. the damping rate rises at $2\dot\gamma$, twice the intended rate;
2. it depends on $s_0$, so the term would have a different shape for every choice of window start, and fits at
   different $t_0$ would not be fitting the same physical signal.

### Step 7. What the $s_0$ terms are for

Expand the model's exponent:

$$
-i\omega_p(s - s_0) - \tfrac12\dot\gamma(s^2 - s_0^2)
= \underbrace{\big[-i\omega_p s - \tfrac12\dot\gamma s^2\big]}_{\text{depends on } s}
+ \underbrace{\big[i\omega_p s_0 + \tfrac12\dot\gamma s_0^2\big]}_{\text{constant}} .
$$

The second bracket does not depend on $s$, so it is just a constant factor that can be absorbed into the amplitude:

$$
h_\mathrm{DW}(s) = A' \exp\!\Big[-i\omega_p s - \tfrac12\dot\gamma s^2\Big],
\qquad A' = A\, e^{\,i\omega_p s_0 + \frac12\dot\gamma s_0^2} .
$$

So the $s_0$ terms only make $A$ the value of the term at the window start ($h_\mathrm{DW}(s_0) = A$), the same
convention as the QNM columns. The shape of the term is fixed in time relative to the peak, whatever $t_0$ is.

### Step 8. Why it is called a Gaussian

Take the logarithm of the amplitude, using the $A'$ form:

$$
\ln|h_\mathrm{DW}(s)| = \ln|A'| - \gamma_p\, s - \tfrac12\dot\gamma\, s^2 .
$$

That is a downward parabola in $s$. Completing the square,

$$
\ln|h_\mathrm{DW}(s)| = \text{const} - \frac{(s - s_c)^2}{2\sigma^2},
\qquad s_c = -\frac{\gamma_p}{\dot\gamma}, \quad \sigma = \frac{1}{\sqrt{\dot\gamma}} ,
$$

so the amplitude $|h_\mathrm{DW}|$ is a Gaussian in time, carried on a wave of constant frequency
$\mathrm{Re}\,\omega_p$.

- Before $s_c$, the damping rate $\gamma_p + \dot\gamma s$ is **negative**: the term grows. This is what lets it
  describe the rise into the merger, which no QNM can do (every QNM decays forward in time).
- At $s_c$ the damping rate passes through zero and the amplitude peaks.
- After $s_c$ it decays ever faster, so it switches off a few tens of $M_f$ after the peak and leaves the QNMs.

### Step 9. Numbers for SXS:BBH:0305

With $\chi_f = 0.692$: $\omega_{220} = 0.5291 - 0.0811i$, so

$$
\omega_p = 0.91 \times 0.5291 - 1.19 \times 0.0811\, i = 0.4815 - 0.0965i ,
$$

$$
s_c = -0.0965/0.008 \approx -12\,M_f , \qquad \sigma = 1/\sqrt{0.008} \approx 11\,M_f .
$$

The direct wave peaks about $12\,M_f$ before the strain peak, lasts about $\pm 11\,M_f$, and oscillates at 91% of the
fundamental mode's frequency.

---

## Free parameters

The only free parameter of the term is its complex amplitude $A$. Its frequency, damping and timing all follow from
$(M_f, \chi_f)$ through $\omega_{220}$, so it adds no nonlinear parameters to the fit. When the fit varies the trial
remnant, the term moves with it.

## In detector data (GW250114)

It is the same term in SI units:

- $f_\mathrm{DW} = 0.91\, f_{220}(M, \chi)$;
- $g_\mathrm{DW} = 1.19\, g_{220}(M, \chi)$;
- $\dot\gamma = 0.008 / (M\, T_\odot)^2$.

Like the QNMs, it enters through four marginalised quadratures: $F_+$ and $F_\times$, each times $\cos$ and $\sin$.

## Calibration

The three numbers ($0.91$, $1.19$, $0.008$) are calibrated on NR, not free. They come from maximum-likelihood fits
(`7_term_models.py`) to the news of 12 SXS runs, with $\dot\gamma = 0.008$ chosen to agree with fits where it was free
(which gave $0.003$–$0.016$). The derivation is in `notes/tied_gaussian_derivation.html`.

Anchoring to the light ring instead, $\omega_p = 0.87\, m\Omega_\mathrm{LR} - 0.55\, i\lambda$, is the same to within
1.3% (real part) and 3% (damping) for $\chi_f \le 0.95$, and gives indistinguishable results on 0305
(`15_mismatch_0305.py`, term `DW_LR`).

Code: `dw_term.py` (NR) and `gw250114/fast_grid.py` (detector data).
