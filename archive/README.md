# Direct waves: Bayesian modelling

Investigations of the non-QNM ("direct wave") part of the early ringdown with [BayRNR](https://github.com/Richardvnd/BayRNR),
following up arXiv:2610.25176 and arXiv:2606.25021 (code: `direct_waves_LR`, `direct_waves`).

## Method

Every fit is linear in the amplitudes once the frequencies are fixed, so for an extra term `A f(theta; t)` added to a
set of fixed-frequency QNMs, all amplitudes are marginalised analytically and the likelihood of `theta` is evaluated on
a grid (or optimised) instead of sampled with MCMC (`core.ExtraTerm`). The QNM columns are projected out with an SVD,
which stays accurate with many overtones, and the extra amplitude has a Gaussian prior whose width is the largest
|data| in the window (a flat prior makes the evidence diverge wherever the extra term is nearly a combination of the
QNMs). As the prior widens, Delta chi^2 is the |b|^2 of BayRNR's significance; this was checked against
`bayrnr.fit` to 1e-9.

Noise: BayRNR's GP model with its pooled hyperparameters, its amplitude set by the residual between the two highest
resolutions. For the extrapolated SXS runs the lower resolution is aligned to the higher in time *and phase* over the
inspiral (`core.aligned_residual`); BayRNR's `sxs_gp` aligns in time only, and the phase offset between levels then
dominates the residual. CCE runs use their pretrained (superrest) models.

Times are in units of the remnant mass from the peak of the (2,2) strain; frequencies are `M_f omega`.

## Scripts

| Script | What it does |
|---|---|
| `core.py` | Data, noise, Kerr / light-ring / horizon frequencies, the extra-term likelihood, least squares, the rational filter |
| `1_explore.py`, `1_explore_plot.py` | Likelihood maps over the complex plane for four runs, for several QNM contents and start times |
| `2_catalogue.py` | Free-frequency fits over the 106 aligned runs of arXiv:2610.25176 (App. A), with evidences against adding the next overtone |
| `3_injection.py`, `3_injection_plot.py` | The same analysis on a QNM-only signal and on a QNM + light-ring signal |
| `4_mismatch_remnant.py`, `4_mismatch_remnant_plot.py` | Mismatch curves and remnant mass/spin recovery with and without the light-ring term |
| `5_time_dependence.py`, `5_time_dependence_plot.py` | Fixed vs linearly evolving complex frequency; amplitude stability |
| `6_population.py`, `6_population_plot.py` | Catalogue summary: consistency, drift, candidate relations, comparison with the rational filter, sensitivity |
| `8_detectability.py` | Ringdown SNR needed for the extra term to matter in detector data (white-noise estimate) |
| `7_*.py` | Candidate parametrisations of the extra term (fixed, drifting, Gaussian); remnant bias when it is a nuisance |
| `9_frequency_tracks.py` | The tied Gaussian's frequency evolution against the direct-wave tracks of arXiv:2610.25176 (Fig. 2) |
| `dw_term.py` | The tied Gaussian direct-wave term: h_DW = A exp[-i w_p (s - s0) - gdot (s^2 - s0^2)/2] |
| `10_overtone_*.py` | Mismatch with increasing overtones, and nonlinear least-squares remnant recovery, with and without the term |
| `11_noise_injection*.py` | The same with detector-like noise, where only the 220 and perhaps the 221 are measurable |
| `12_amplitude_stability.py` | Amplitude stability against start time for CCE:0010 |
| `13_hierarchical*.py` | Free-frequency Bayesian fits over the SXS runs, combined hierarchically |
| `14_fig2_tracks*.py` | Fig. 2 of arXiv:2610.25176 unscaled for ten aligned SXS runs (downloaded via `sxs`), against the tied Gaussian raw and after the same filter |
| `15_mismatch_0305*.py` | As 4_mismatch_remnant for SXS:BBH:0305 only, t0 = -30..30 M_f, n <= 0..4, with no extra term, the constant LR term, or the tied Gaussian anchored to the 220 or to the light ring; plus the fits split into QNM and extra-term parts |
| `16_freefreq_0305*.py` | Free-frequency search for the fundamental mode in SXS:BBH:0305 (one free damped sinusoid, BayRNR GP likelihood on adaptive grids), t0 = -20..10 M_f, alone and with the tied Gaussian DW fixed at the true remnant; cf. Fig. 2 of arXiv:2509.08099 |
| `17_envelopes*.py` | Is there an equally simple DW envelope that works better? Gaussian (current and recalibrated), sech, sech decaying at kappa, Lorentzian and a damped sinusoid, calibrated on five aligned runs and tested on five others (mismatch and remnant error) |
| `19_recalibrate_recovery*.py` | The tied DW's three constants (carrier, damping, gdot) recalibrated to minimise the remnant error rather than the mismatch, on the 17_envelopes training runs and t0 = -20..0, N = 0..2; tested on the other five runs. Result (0.940, 1.547, 0.0063), `fast_grid.DW_VARIANTS["dwrec"]` (`figs/19_recalibrate_recovery.png`). With the argument `strain`, the same on the (2,2) strain: (0.910, 1.723, 0.0079), `DW_VARIANTS["dwrec_h"]` |
| `gw250114/` | Reanalysis of the GW250114 ringdown with the term in `ringdown` (see `gw250114/README.md`) |
| `notes/` | The derivation of the tied Gaussian term (`tied_gaussian_derivation.html`) and the earlier report |

Run everything through `./run.sh script.py ...`, which limits each process to one thread (parallel runs otherwise
oversubscribe the cores). `simulations.txt`, `plot_config.py` and `stylesheet.mplstyle` are copied from
`direct_waves_LR`.
