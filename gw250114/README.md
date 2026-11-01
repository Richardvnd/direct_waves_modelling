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
