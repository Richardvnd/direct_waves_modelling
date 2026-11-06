# GW250114 ringdown reanalysis with the tied Gaussian direct-wave term

Reruns of the LVK `ringdown` analyses in *Black Hole Spectroscopy and Tests of GR with GW250114*
(arXiv:2509.08099, LIGO-P2500461), with and without the tied Gaussian direct-wave (DW) term, to reproduce Figs. 1,
2 and 4. The inspiral is not reanalysed: the data, noise model, sky location and t_peak are the LVK ones.

## Setup

1. **LVK data release** (not in git; 1.6 GB download, 2.8 GB extracted). Download the TGR companion results, Zenodo 17018009 (`tgr.tar.gz`),
   and extract it so that `gw250114/lvk_release/TGR_companion_S250114ax_results/` exists. Needed:
   `gw250114_ringdown_results/results/`, `gw250114_bilby/bilby-NRSur7dq4_prod/pesummary/samples/posterior_samples.h5`,
   `gw250114_pseobnr/` and the pyRing `*_Kerr_{221,222}_*M_weighted_posterior/Nested_sampler/posterior.dat` files.
   On the Cambridge desktop it was in `/scratch/rvnd2/gw250114/lvk_release` (symlinked here).
2. **ringdown with the DW term.** Clone https://github.com/maxisi/ringdown, check out `dee4418` (the version the LVK
   used, `1.0.1.dev312+gdee4418`) into `gw250114/ringdown`, and `git apply ../ringdown_direct_wave.patch`.
   The patch only touches `ringdown/model.py`:
   - `make_model(..., dw=False, dw_dt=0.0, dw_ref=None, whitened_input=False)`.
   - `dw=True` adds one extra marginalised column with f = 0.91 f_220, gamma = 1.19 gamma_220 and a quadratic decay
     with gdot = 0.008 / (M T_MSUN)^2, tied to the sampled (M, chi). `dw_dt` is the start time after the peak
     (in seconds), so the term is h_DW = A exp[-i w_p (s - s0) - gdot (s^2 - s0^2)/2]. `dw_ref = (M, chi)` ties it
     to fixed values instead; it is used for 2DS, which has no M or chi (IMR: 68.41, 0.68).
   - `whitened_input=True` takes inverse Cholesky factors instead of Cholesky factors. It is the same likelihood
     (to 1e-12 relative) and ~10x faster. Without it each fit takes ~10 h.
3. **Environment** (Python 3.12): `pip install -e ringdown jax==0.4.38 jaxlib==0.4.38 numpyro==0.18.0
   arviz==0.23.4 qnm==0.4.4 seaborn==0.13.2 h5py`. Edit the python path in `run.sh`.

## Running

- `./run.sh rerun.py MODEL K [--dw]` fits one model at start time K t_M after the peak (t_M = 68.41 Msun, the LVK
  grid). MODEL is one of `220`, `220+221`, `220+221+222`, `2DS`, `220+d221`, `d220+221+d440`. It writes
  `results/MODEL[_dw]/tK.npz`.
- `./queue.sh [jobs file]` runs a job list four at a time (16 cores) and skips results that already exist.
  `jobs.txt` is everything (Fig. 1 at t0 = 0..15); `jobs_fig24.txt` is only the Fig. 2 and Fig. 4 runs.
- `./run.sh plots.py [fig1r fig1dw fig2r fig2dw fig4]` makes the figures in `figs/`.

Model and sampler settings are copied from the LVK config files: NUTS, dense mass, 4 chains, 1000 warm-up and 1000
draws, doubled until the minimum ESS is reached. There are two differences:
- 220+d221 uses 2500 draws per chain; the LVK used 10000.
- `d220+221+d440` is not an LVK run. It is a post-peak ringdown analogue of their full-signal pSEOBNR test
  (Fig. 4), with df and dg free on the 220 and 440 modes.

Each fit takes 1–7 h with four running at once.

## Fast grid fits (mass and spin)

`fast_grid.py` evaluates the same likelihood and priors as the ringdown fits on an (M, chi) grid. The quadratures are
marginalised exactly, and the a_scale of each component is integrated on log-spaced nodes. It matches ringdown's
stored log-likelihoods to 1e-4, and the NUTS posteriors (LVK and `rerun.py`, with and without the DW term) to
< 0.3 Msun and 0.01 in chi. A fit takes 1-60 s instead of hours. Only the LVK release is needed; ringdown is not.

- `python fast_grid.py [MODEL ...] [--k K ...] [--dw both|yes|no]` writes `results/grid/MODEL[_dw]/tK.npz`
  (default: 220, 220+221, 220+221+222 and 220+440 at t0 = 0..20 t_M, with and without DW; ~25 min in all).
- Start times before the peak (not in the LVK release) use segments rebuilt from the GWOSC 16 kHz strain
  (`gwosc_data.py`; download the two `*_GWOSC_O4b_16KHZ_R1-1420877824-4096.hdf5` files into `gwosc/`). The LVK
  frames are the GWOSC strain advanced by half a 16 kHz sample. With that shift the rebuilt segments match LVK's to
  1e-4, and the posteriors to |d log p| < 1e-3, at t0 = 0, 3, 7 and 15. Run `python fast_grid.py --k $(seq -20 -1)`.
- Overtone models up to 220+...+227 (a_scale_max 5e-19, as for 220+221+222) are also defined. Beyond 4 components the
  a_scale integral uses 4096 Sobol points instead of the product grid. This agrees with the product grid to ~0.5 Msun
  and 0.3 in ln Z, with a seed-to-seed scatter of ~1 Msun and ~1 in ln Z at 8 components. Run several fits at once
  with one thread each (as `run.sh` does): multithreaded processes running side by side are ~50x slower.
- `python fast_grid_plots.py` makes `figs/fig9_fast.png` (paper Fig. 9, plus the DW versions) and
  `figs/mchi_scan.png` (M, chi, IMR consistency and the DW Bayes factor against t0).
- `python fast_grid_amplitudes.py [MODEL]` draws the amplitude of every component back from the grid fits (a_scale
  node and quadratures from their conditionals; matches the NUTS reruns at t0 = 0, 6, 12), plus a noise-only reference
  with the data replaced by noise. `python fast_grid_amplitudes_plot.py [MODEL]` makes `figs/fig1_amplitudes_fast.png`:
  Fig. 1 for 220, 221, 222 and the DW at t0 = -20..20 t_M, at t0 and extrapolated to the peak with each component's
  own envelope (flat = the same signal at every t0).
- `python fast_freefreq.py [--a-max A] [--wide]`: the 220 fixed at IMR (68.41, 0.68) plus one free damped sinusoid on an
  (f, 1/tau) grid at t0 = 0..15 t_M, and the same search on noise-free injections of the best-fit 220+221 and 220+DW,
  with ln Z of 220, 220+221, 220+DW and 220+free (~1 min). `--wide` uses f = 20-2000 Hz and tau = 0.1-50 ms
  (~12 min); run it with `--a-max 1e-18`. `--fix-dw` fixes the DW as well as the 220 (f = 50-1000 Hz, tau = 0.2-50 ms,
  t0 = -10..15, ~20 min), with injections of 220+DW+221 and 220+DW. `python fast_freefreq_plot.py [RUN]` (RUN = a1e-19, a1e-18_wide or a1e-19_fixdw) makes
  `figs/freefreq_fast[_RUN].png`, t0 = 0..8.
- `python fast_grid.py 220 220+221 220+221+222 --dw dwcal20 --k $(seq -20 15)` uses the DW recalibrated on NR start
  times -20..0 (`17_envelopes.py`; `fast_grid.DW_VARIANTS`) instead of the tied one; `fast_freefreq.py --fix-dw
  --dw-variant dwcal20` the same for the free search. `python fast_grid_dwcal_plot.py` compares the two variants
  (`figs/dwcal20_fast.png`).
- `--dw dwrec` / `--dw-variant dwrec`: the tied DW recalibrated for remnant recovery (`../19_recalibrate_recovery.py`);
  `fast_grid_dwcal_plot.py` shows all three variants.
- `python fast_deviation.py [MODEL ...] [--dw-variant V]` and `python fast_deviation_plot.py [--dw-variant V]`: the
  analogue of the pSEOBNR deviation test (Fig. 9 of arXiv:2607.19293) for GW250114, f_220 = f_GR (1 + df),
  tau_220 = tau_GR (1 + dtau) with the remnant from the IMR posterior, for 220, 220+221, 220+DW and 220+221+DW, against
  the LVK pSEOBNRv5PHM posterior (`figs/deviation_fast[_dwrec].png`).
- `python fast_deviation.py 220+d221 220+d221+DW [--dw-variant dwrec] --k -10 -5 -3 0 3 6 9` and
  `python fast_deviation221_plot.py`: the Kerr test of the 221 (ringdown's 220+d221, f_221 = f_Kerr e^df,
  g_221 = g_Kerr e^dg) with and without the DW, remnant from the IMR posterior, against the LVK release and the NUTS
  reruns with (M, chi) free (`figs/deviation221_fast.png`).
- `python injections.py` and `python injections_plot.py`: SXS:BBH:0305 (fitted to the event) and best-fit 220+DW
  injections into ten off-source noise segments and zero noise, through the same fixed-remnant evidences and free
  second-mode search as the data (`figs/injections.png`). Would the NR 221 be seen under the DW?
- `python lvk221_injections.py` and `python lvk221_injections_plot.py`: injections of the LVK ringdown 220+221 fit at
  t0 = 6 t_M (release posterior draws, continued as pure QNMs): their 220+221 alone (a), and their 221 on top of a
  220+DW fitted to the data minus it (b; b_lo with the 5th-percentile 221 amplitude), in 56 off-source noise segments
  and zero noise, through the same analyses as the data. Would their 221 be seen on top of the DW?
  (`figs/lvk221_injections.png`). `python fig2_comparison.py`: our free mode against their Fig. 2 posteriors.
- `python fig9_early_dw.py`: fig9_early with the 222 replaced by the DW (tied and dwrec), all three-component models
  with a_scale_max = 5e-19 (`fast_grid.py 220+221_hi --dw yes` / `--dw dwrec`; `figs/fig9_early_dw.png`).
- News against strain: every DW calibration above was made on the (2,2) news, but GW data are strain. A Gaussian in
  the news integrates to an erfc in the strain, which is a tied Gaussian again to ~1e-6 mismatch with shifted
  constants. `fast_grid.DW_VARIANTS["dw_h"]` = (0.876, 1.240, 0.0083) is the tied DW converted to strain (at chi_f =
  0.68); `["dwrec_h"]` = (0.910, 1.723, 0.0079) is the recalibration for remnant recovery on the strain
  (`../19_recalibrate_recovery.py strain`). `python fast_freefreq.py --dw-variant dw_h` (and `--fix-dw`) and
  `fast_freefreq_plot.py a1e-19_dw_h`; `python fig9_early_dw.py strain` (`fast_grid.py 220+221_hi --dw dw_h` /
  `--dw dwrec_h`; `figs/fig9_early_dw_strain.png`); `python dw_news_strain.py`: the three DWs against time
  (`figs/dw_news_strain.png`).
- `python dw_trajectory.py`: the tied DW's instantaneous (M_f Re w, M_f gamma) from -20 to +20 t_M against the IMR
  220, 221 and 222 (`figs/dw_trajectory.png`).
- `python nr_overtone_ratio.py`: A_221 / A_220 at the peak in 0305 fits with and without the DW, to compare with
  `fast_grid_amplitudes.py 220+221`.
- `python fast_grid_waveforms.py [MODEL]` plots the whitened data with the MAP fits, with and without the DW term, at
  t0 = -20..10 t_M (`figs/waveforms_fast*.png`), and the same fits in H1 strain split into QNM and DW parts.

## Status (1 Nov 2026)

**Done**
- Fig. 1: t0 = 0, 3, 6, 9 and 12 t_M for all six variants (220+221, 220+221+222 and 2DS, each ±DW), plus 220+221
  and 220+221+DW at t0 = 15. `figs/fig1_reproduction.png` and `figs/fig1_dw.png` were made from these.
- Fig. 2: all four LVK-model fits (220+d221 at t0 = 3, 6, 9 and 2DS at t0 = 9). `figs/fig2_reproduction.png` is
  final.

**Not done**
- The intermediate Fig. 1 start times (1, 2, 4, 5, ...) and the remaining t0 = 15 fits. These were abandoned
  deliberately. `./queue.sh` (no argument) finishes them.

**Results so far**
- *Reproduction.* The reruns match the LVK data release at every start time checked: Fig. 1 amplitudes, and Fig. 2
  contours for 220, 221 and 2DS. At t0 = 6 the medians of a, f and g agree to within 0.03 sigma.
- *DW at the peak, 220+221.* A_DW = 0.73 [0.31, 1.2] x 1e-20 is non-zero and decreases with t0. A221 drops from
  0.56 to 0.42, and M moves from 71.4 to 69.9 (IMR: 68.4) with a wider interval.
- *DW, 220+221+222.* The early-time A221 excess over the exponential decay predicted from t0 = 6
  (about 0.9 at t0 = 0 and 3) falls to about 0.45 with the DW term, below the predicted curve rather than above it.

**Next**
1. The four `d220+221+d440` (Fig. 4 analogue) fits were still running after 8-10 h when the machine shut down, with
   no ESS doubling yet; they are not in `results/`. Rather than rerun them with NUTS as is, first speed up the fits
   (shorter segment, or a GPU; see below), then `./queue.sh jobs_fig24.txt`. Fig. 2 (both versions) is complete.
2. Run `./run.sh plots.py fig4`. `figs/fig4.png` in git is an old plotting test, not a result.
3. Check that the fall of A_DW with t0 matches the term's own decay, exp(-gamma_DW dt - gdot dt^2/2), i.e. that the
   fits see one consistent DW rather than a different one at each start time.

**Speed.** One likelihood call with its gradient costs about 13 ms (2 x 2458 x 2458 whitening for the 0.6 s LVK
segment), and NUTS needs about 100-150 calls per iteration, so a fit takes hours on one CPU core per chain. Options, in
order of payoff:
- a grid or nested sampler for the plain QNM models (mass, spin and the amplitude scales);
- a GPU with fast float64;
- a 0.1-0.2 s segment (check against the LVK results at one t0 first);
- whiten the data once instead of on every call.
