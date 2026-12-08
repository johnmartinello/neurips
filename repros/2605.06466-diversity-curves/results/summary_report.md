# Reproduction Summary — *Diversity Curves for Graph Representation Learning* (`arXiv:2605.06466v2`)

**Verdict:** `verified`

> Primary unmodified run reproduces Diversity Curves silhouette 0.423 ± 0.034 (paper: 0.423 ± 0.034; Table 1: 0.42 ± 0.03), exceeding best baseline Kernel Shortest Path (0.284 ± 0.044, paper: 0.284 ± 0.044) by +0.139 (> resample std). Across all 10/10 independently regenerated 240-graph datasets, Diversity Curves silhouette stays in [0.436, 0.492] (mean 0.462 ± 0.019, all >= 0.35) and exceeds the best baseline by +0.129 to +0.165.

## Table 1 Comparison (Primary Unmodified Upstream Run, 240 Graphs)

| Method | Paper Table 1 Silh. | Paper Table S.1 Silh. | Observed Silh. | Δ Silh. | Paper Table S.1 Acc. | Observed Acc. | Δ Acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diversity Curves (ours) | 0.42 ± 0.03 | 0.423 ± 0.034 | 0.423 ± 0.034 | +0.000 | 0.904 ± 0.059 | 0.904 ± 0.059 | +0.000 |
| Kernel WL Opt. Assig. | 0.02 ± 0.00 | 0.019 ± 0.004 | 0.019 ± 0.004 | +0.000 | 0.900 ± 0.046 | 0.900 ± 0.046 | +0.000 |
| Kernel Shortest Path | 0.28 ± 0.04 | 0.284 ± 0.044 | 0.284 ± 0.044 | +0.000 | 0.771 ± 0.073 | 0.771 ± 0.073 | -0.000 |
| TopER | -0.06 ± 0.02 | -0.055 ± 0.020 | -0.055 ± 0.020 | -0.000 | 0.700 ± 0.096 | 0.700 ± 0.096 | +0.000 |
| NetLSD | 0.06 ± 0.04 | 0.055 ± 0.038 | 0.055 ± 0.038 | +0.000 | 0.900 ± 0.033 | 0.900 ± 0.033 | +0.000 |
| FEATHER | 0.11 ± 0.02 | 0.108 ± 0.023 | 0.108 ± 0.023 | -0.000 | 0.750 ± 0.091 | 0.750 ± 0.091 | +0.000 |
| SpectralZoo | 0.05 ± 0.03 | 0.050 ± 0.031 | 0.050 ± 0.031 | +0.000 | 0.721 ± 0.088 | 0.721 ± 0.087 | -0.000 |
| PH Vietoris-Rips | -0.01 ± 0.03 | -0.010 ± 0.031 | -0.010 ± 0.031 | -0.000 | 0.783 ± 0.067 | 0.783 ± 0.067 | +0.000 |

## Official Falsification Test: 10 Independently Regenerated 240-Graph Datasets

- **Pass rate (DivCurves ≥ 0.35 AND margin > max/combined resample std):** **10/10**
- **Diversity Curves silhouette across seeds:** 0.462 ± 0.019 (min 0.436, max 0.492)
- **Best baseline silhouette across seeds:** 0.308 ± 0.019
- **Margin (DivCurves − Best Baseline):** +0.154 (range +0.129 to +0.165)

## Secondary Diagnostic: Upstream `make_splits` CV Index-Leakage Caveat (Accuracy Column Only)

In unmodified `diversity_curves/utils.py` (`make_splits`, lines 53–61), `GroupShuffleSplit` positional indices (`0..215`) are stored directly as training indices without mapping through `train_ok_split[...]`. Across the 10 folds, this leaks **189/240** test graphs (78.8% mean per fold) into training and excludes indices 216–239. **This does not affect Silhouette Score or any clustering metric** (the official claim), but it does affect the Accuracy column of Table 1:

| Method | Unmodified Upstream Acc. (Leaked) | Leakage-Fixed Inner Split Acc. | Clean 10-Fold Outer Acc. | Δ (Clean − Leaked) |
|---|---:|---:|---:|---:|
| Diversity Curves (ours) | 0.904 ± 0.059 | 0.892 ± 0.053 | 0.896 ± 0.043 | -0.008 |
| NetLSD | 0.900 ± 0.033 | 0.887 ± 0.062 | 0.917 ± 0.053 | +0.017 |
| FEATHER | 0.750 ± 0.091 | 0.729 ± 0.054 | 0.742 ± 0.061 | -0.008 |
| Kernel WL Opt. Assig. | 0.900 ± 0.046 | 0.833 ± 0.077 | 0.863 ± 0.075 | -0.037 |
| Kernel Shortest Path | 0.771 ± 0.073 | 0.750 ± 0.072 | 0.771 ± 0.065 | +0.000 |
| TopER | 0.700 ± 0.096 | 0.633 ± 0.069 | 0.662 ± 0.098 | -0.037 |
| SpectralZoo | 0.704 ± 0.029 | 0.658 ± 0.069 | 0.662 ± 0.078 | -0.042 |
| PH Vietoris-Rips | 0.783 ± 0.067 | 0.742 ± 0.061 | 0.750 ± 0.062 | -0.033 |
