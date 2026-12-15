# ***Black hole spectroscopy: beyond quasinormal modes***: DW model and NR code

This repo contains the analysis and plotting scripts for ***Black hole spectroscopy: beyond quasinormal modes***. The
model itself is implemented in the Bayesian Ringdown Numerical Relativity code, [`BayRNR`](https://github.com/Richardvnd/BayRNR).

## Setup

```
conda env create -f environment.yml
conda activate mainvenv
```

This installs `BayRNR` and the [`ringdown`](https://github.com/Richardvnd/ringdown) fork directly from GitHub, pinned to
the commits used for the paper.

## Data

- **Ext-CCE runs** (all figures): SXS:BBH_ExtCCE waveforms mapped to the superrest frame, Lev5 and Lev4, as `BayRNR`'s
  pretrained noise models assume.
- **Extrapolated SXS runs** (`0_calibration.py` only): the runs in `simulations.txt`, loaded with `bayrnr.load_sxs`
  from the local `sxs` cache.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{TODO,
  author        = {TODO},
  title         = {Black hole spectroscopy: beyond quasinormal modes},
  year          = {2026},
  eprint        = {TODO},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc}
}
```

You may also want to cite the light-ring direct-wave model it builds on, arXiv:2610.25176.
