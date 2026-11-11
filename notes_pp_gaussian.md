# The prompt part as a Gaussian: derivation and notation (Fig. 7)

## Notation

| Symbol | Meaning |
|---|---|
| $M$, $\chi$ | remnant mass and dimensionless spin |
| $s = (t - t_{\rm peak})/M$ | time from the peak of the (2,2) strain, in units of $M$ |
| $\Omega_{\rm LR}$, $\lambda$ | orbital frequency and Lyapunov exponent of the prograde equatorial light ring of Kerr($M$, $\chi$), in units of $1/M$ (`core.light_ring` returns $m\Omega_{\rm LR} - i\lambda$) |
| $\alpha, \beta, \gamma$ | PP constants (`bayrnr.core.GDW` = 0.8584, 0.7328, 0.00778) |
| $\omega^{(0)}_{\rm PP}$, $\omega^{(1)}_{\rm PP}$ | zeroth- and first-order Taylor coefficients of the PP frequency |
| $s_*$, $\sigma$ | peak time and width of the PP envelope |

Convention: $h \propto e^{-i\omega t}$, so $\mathrm{Re}\,\omega$ is the angular frequency and $-\mathrm{Im}\,\omega$ is the damping rate (a positive damping rate means the signal decays).

## 1. Frequency as a Taylor series about the peak

$$
M\omega_{\rm PP}(s) = \omega^{(0)}_{\rm PP} + \omega^{(1)}_{\rm PP}\, s + \dots,
\qquad
\omega^{(0)}_{\rm PP} = \alpha\, m\Omega_{\rm LR} - i\beta\lambda,
\qquad
\omega^{(1)}_{\rm PP} = -i\gamma .
$$

- **PP$^{(0)}$** keeps only the first term: a damped sinusoid at $\omega^{(0)}_{\rm PP}$.
- **PP$^{(1)}$** keeps both terms. Only the damping rate drifts; the oscillation frequency stays at $\alpha m\Omega_{\rm LR}$:

$$
-\mathrm{Im}\, M\omega_{\rm PP}(s) = \beta\lambda + \gamma s .
$$

## 2. Integrating the phase gives a Gaussian

For a frequency that changes with time, the signal is the exponential of the integrated frequency:

$$
h_{\rm PP}(s) = A \exp\!\left[-i\int_0^s M\omega_{\rm PP}(s')\,ds'\right]
= A \exp\!\left[-i\omega^{(0)}_{\rm PP}\, s - i\omega^{(1)}_{\rm PP}\,\frac{s^2}{2}\right].
$$

Substituting $\omega^{(1)}_{\rm PP} = -i\gamma$ (so $-i\omega^{(1)}_{\rm PP} = -\gamma$) gives

$$
h_{\rm PP}(s) = A\, e^{-i\alpha m\Omega_{\rm LR}\, s}\; \exp\!\left[-\beta\lambda\, s - \tfrac{1}{2}\gamma s^2\right].
$$

The first factor is a pure oscillation. The second is the real envelope.

## 3. Completing the square: peak time $s_*$ and width $\sigma$

$$
-\beta\lambda\, s - \tfrac{1}{2}\gamma s^2
= -\frac{\gamma}{2}\left(s + \frac{\beta\lambda}{\gamma}\right)^2 + \frac{(\beta\lambda)^2}{2\gamma},
$$

so

$$
|h_{\rm PP}(s)| = A_{\rm max}\, \exp\!\left[-\frac{(s - s_*)^2}{2\sigma^2}\right],
\qquad
s_* = -\frac{\beta\lambda}{\gamma},
\qquad
\sigma = \frac{1}{\sqrt{\gamma}},
\qquad
A_{\rm max} = A\, e^{(\beta\lambda)^2/2\gamma}.
$$

- $s_*$ is the time when the PP envelope peaks. It is negative, so the PP peaks *before* the strain peak. This is also when the damping rate passes through zero, $-\mathrm{Im}\,M\omega_{\rm PP}(s_*) = 0$:
  - **for $s < s_*$**, the PP grows (negative damping rate; this is the region of Fig. 2 below zero);
  - **for $s > s_*$**, it decays, faster and faster.
- $\sigma$ is the standard deviation (in $M$) of the Gaussian envelope. The full width at half maximum is $2\sqrt{2\ln 2}\,\sigma \approx 2.35\,\sigma$.
- $A$ is the amplitude at $s = 0$, the strain peak. $A_{\rm max}$ is the amplitude at the PP's own peak.

Inverting:

$$
\gamma = \frac{1}{\sigma^2}, \qquad \beta = -\frac{s_*}{\lambda\,\sigma^2}.
$$

With the global constants, $\sigma = 11.3\,M$ for every spin. $s_*$ varies only through $\lambda(\chi)$, from about $-18.1\,M$ at $\chi = 0$ to about $-10.4\,M$ at $\chi = 0.95$ (the grey dashed curve in Fig. 7).

## 4. Why $s_*$ and $\sigma$ rather than $\beta$ and $\gamma$

Suppose the reference time is moved by $\delta$, so that $s = s' + \delta$. Then

$$
\beta\lambda s + \tfrac{1}{2}\gamma s^2
= \text{const} + (\beta\lambda + \gamma\delta)\, s' + \tfrac{1}{2}\gamma s'^2 .
$$

The constant term goes into $A$, so the signal is exactly the same with

$$
\gamma' = \gamma, \qquad \beta' = \beta + \frac{\gamma\,\delta}{\lambda}, \qquad s_*' = s_* - \delta .
$$

So $\beta$ is tied to which time is called zero (here, the peak of the (2,2) strain), and an error in $t_{\rm peak}$ looks like a change in $\beta$. $s_*$ moves by exactly $\delta$, and $\sigma$ does not change at all. In the per-run fits this means $\beta$ and $\gamma$ trade off against each other, while $s_*$ and $\sigma$ are well determined. This is why the χ ≈ 0.95 outlier in $\beta$ (≈ −0.33) lands on the trend in $s_*$.

$\alpha$ is unaffected by this shift: a time shift only changes the constant phase, which also goes into $A$.

## 5. What Fig. 7 shows

The calibration (`0_calibration.py`):
- (2,2) strain of 114 non-precessing runs;
- five fixed QNMs, $(2,2,0)$, $(2,2,1)$, their mirrors and $(3,2,0)$, plus PP$^{(1)}$, fitted by linear least squares;
- windows starting at $t_0 \in \{-15, -10, -5, 0\}\,M$ with length $T = 15\,M$ (up to the strain peak: for later starts the PP and the $(2,2,1)$ are nearly degenerate);
- cost: the mean over runs and windows of $\log(|h - \text{fit}|^2/|h|^2)$, minimised over $(\alpha, \beta, \gamma)$.

The windows cover $s \in [-15, 15]$, so for most spins the fitted data reach back to around $s_*$; at low spin ($s_* \approx -20\,M$) the peak is still slightly extrapolated.

| Element | Meaning |
|---|---|
| dots | $(\alpha, \beta, \gamma)$ calibrated on each run alone, converted to $(\alpha, s_*, \sigma)$ at that run's $\chi$; colour = mass ratio $q$ |
| red squares | calibration over each of 6 equal-count spin bins (19 runs each), plotted at the bin's median $\chi$; horizontal bars span the bin |
| grey dashed | global constants `bayrnr.core.GDW`; $s_*$ curves only through $\lambda(\chi)$ |

Bin values (`7_spin_dependence.py` output):

| $\chi$ | $\alpha$ | $\beta$ | $\gamma$ | $s_*\,[M]$ | $\sigma\,[M]$ |
|---|---|---|---|---|---|
| 0.11 | 0.862 | 0.767 | 0.0068 | −21.6 | 12.1 |
| 0.33 | 0.861 | 0.739 | 0.0071 | −19.8 | 11.9 |
| 0.50 | 0.858 | 0.723 | 0.0083 | −16.2 | 11.0 |
| 0.62 | 0.850 | 0.681 | 0.0098 | −12.5 | 10.1 |
| 0.72 | 0.851 | 0.645 | 0.0112 | −9.9 | 9.5 |
| 0.86 | 0.873 | 0.356 | 0.0166 | −3.2 | 7.8 |

Reading it:
- $\alpha$ does not depend on spin.
- The PP peak moves from about $-22\,M$ towards the strain peak as $\chi \to 1$ (correlation with $\chi$: +0.90).
- The width narrows from about 12 to about 8 $M$ (correlation −0.53 per run; a few χ > 0.9 runs are outliers).
- There is no clear trend with mass ratio.
