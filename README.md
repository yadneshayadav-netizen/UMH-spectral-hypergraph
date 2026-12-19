# UMH: Unified Multi-representation Hypergraph operator

Code for the paper

> Y. Yadav, S. G. Jakkewad, G. A. Dhanorkar,
> **A Unified Mathematical Framework for Multi-Representation Image Analysis Using Spectral Graphs and Hypergraphs**,
> submitted to *Signal Processing* (Elsevier).

Each image representation (colour, texture, multi-scale regions, boundaries, optionally deep features) is encoded as a
hypergraph on common superpixel nodes and fused into one jointly normalised spectral operator (the UMH operator).
This repository reproduces every table and figure in the paper and numerically verifies all propositions.

## Installation
```bash
pip install -r requirements.txt
```
Python 3.10+. `torch` and `timm` are needed only for the deep-feature experiment.

## Data (not included)
Download the datasets yourself and place them as follows (paths are relative to the repository root):

| Dataset | Source | Location |
|---|---|---|
| BSDS500 | https://github.com/BIDS/BSDS500 | `data/BSDS500/BSDS500/data/{images,groundTruth}/...` |
| Weizmann segmentation evaluation database (1-obj, 2-obj) | https://www.wisdom.weizmann.ac.il/~vision/Seg_Evaluation_DB/ | `data/weiz/one/1obj/...`, `data/weiz/two/2obj/...` |

**Run every command from the repository root.**

## Quick check: verify the theory (seconds, no data needed)
```bash
python code/verify_theory.py
```

## Reproducing the paper
`results/` already contains the raw result files used in the paper, so tables and figures can be regenerated without
re-running the experiments:
```bash
python code/summarize.py results/test_main.npz     # Table 1, Table 3
python code/stats.py                               # Table 2 (Wilcoxon tests)
python code/cv_select.py                           # Table 4 (cross-validated weights)
python code/summarize_v3.py results/v3_weiz1.npz   # Table 7 (Weizmann 1-obj); also v3_weiz2.npz
python code/figures.py ; python code/fig_landscape.py   # figures -> figures/  (figures.py needs BSDS500)
```

Full re-run (2 CPU cores; times are approximate):

| Step | Command | Paper | Time |
|---|---|---|---|
| Weight selection (val) | `python code/tune_alpha.py 100` ; `python code/tune_lapavg.py 100` | Sec. 6.1 | 10 min |
| Main experiment | `python code/run_bsds.py test results/test_main.npz` | Tables 1-3 | 6 min |
| Robustness | `python code/robustness.py 100` | Fig. 6 | 10 min |
| Cross-validation grid | `python code/cv_grid.py {val,train,test} results/grid8_{split}.npz` | Table 4, Fig. 5 | 3.5 h |
| Pairwise counterparts and baselines | `python code/run_ext.py baselines results/ext_baselines.npz` | Table 5 | 45 min |
| Sensitivity | `python code/run_ext.py sens results/sens_N_K_H.npz N K H` | Table 6 | 2 min each |
| Deep features | `python code/deep_features.py data/deep_bsds <images>` ; `python code/tune5.py` | Sec. 6.8 | 30 min |
| Weizmann + deep view | `python code/run_v3.py {weiz1,weiz2,bsds} results/v3_{ds}.npz` | Table 7 | 10-45 min |
| Semi-supervised | `python code/semisup.py {val,test} results/semisup_{split}.npz` ; `python code/semisup_cmn.py` | Table 8 | 15 min |

## Main files
- `code/umh.py` - hypergraph class and the UMH operator
- `code/representations.py` - the COL, TEX, MS, BD (and DEEP) representations
- `code/metrics.py` - PRI, VoI and segmentation covering (Python re-implementation)
- `code/extra_methods.py` - baselines: pairwise counterparts, SAS-style bipartite graph, co-regularised spectral clustering

## Citation
If you use this code, please cite the paper (details will be added after publication).

## License
MIT (see `LICENSE`).
