# Direct waves: prompt-part modelling of the early ringdown

Scripts for the prompt part (PP, "DW" in the figures, "GDW" in the code) of the early ringdown: a term
exp(-i omega_p s - gamma s^2 / 2), with omega_p = alpha m Omega_LR - i beta lambda set by the prograde light ring
(arXiv:2610.25176), fitted alongside the QNMs with [BayRNR](https://github.com/Richardvnd/BayRNR).
Times are in units of the remnant mass from the peak of the (2,2) strain.

## Setup

```
conda env create -f environment.yml
conda activate mainvenv
```

This expects sibling checkouts of [BayRNR](https://github.com/Richardvnd/BayRNR) and the
[ringdown fork](https://github.com/Richardvnd/ringdown) (with the PP as a mode), both installed editable.
`requirements-lock.txt` lists the exact versions used.

## Data

- **Ext-CCE runs** (all figures): SXS:BBH_ExtCCE waveforms mapped to the superrest frame, Lev5 and Lev4, as BayRNR's
  pretrained noise models assume. Set `PP_CCE` to the directory holding them (see `core.load_cce` for the layout).
- **Extrapolated SXS runs** (`0_calibration.py` only): the runs in `simulations.txt`, loaded with `bayrnr.load_sxs`
  from the local `sxs` cache.

## Scripts

| Script | Output |
|---|---|
| `0_calibration.py` | PP constants (alpha, beta, gamma), spin-weighted, for news and strain (`results/0_calibration.json`); `--per-run` for `3_corner.py` |
| `1_visualisation.py` | `figs/1_visualisation.pdf`: the DW and QNMs in the (2,2) mode |
| `2_freq_viz.py` | `figs/2_freq_viz.pdf`: QNM and PP frequencies over remnant spin |
| `3_corner.py` | `figs/3_corner_{abg,ssig}.pdf`: per-run calibrations |
| `4_mismatch.py` | `figs/4_mismatch.pdf`: mismatch against start time |
| `5_mode_content.py` | `figs/5_mode_content_ranking.pdf`: greedy mode selection against start time |
| `6_amplitude_stability.py` | `figs/6_amplitude_stability.pdf`: (2,2,0) amplitude against start time |
| `6b_amplitude_constants.py` | `figs/6b_amplitude_constants.pdf`: the same with the PP constants varied |
| `example_GW150914.ipynb` | A ringdown fit to GW150914 with the PP, using `ringdown` |

`core.py` holds the shared settings and helpers, and `plot_config.py` with `stylesheet.mplstyle` the figure style. Run
`0_calibration.py` first; the others read its results or use the constants in `core.py`.

By default the figures use CCE:0001, the strain and BayRNR's pretrained white-noise model. The environment variables
`PP_SIM`, `PP_KIND` (`strain` or `news`) and `PP_NOISE` (`WN` or `GP`) change this, and the figure names get a matching
suffix, e.g. `PP_SIM=0010 PP_KIND=news python 4_mismatch.py` writes `figs/4_mismatch_0010_news.pdf`.
