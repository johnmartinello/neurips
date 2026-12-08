# Pre-Registered Reproduction Protocol — Diversity Curves (`arXiv:2605.06466`)

**Status:** Pre-registered before running any experiment (Dec 8, 2026).

---

## 1. Paper & Official Claim Definition

- **Title:** *Diversity Curves for Graph Representation Learning*
- **Authors:** Katharina Limbeck, Nadja Häusermann, Martin Carrasco, Guy Wolf, Bastian Rieck
- **Paper version:** `arXiv:2605.06466v2` (Nov 10, 2026; camera-ready NeurIPS 2026 poster; OpenReview `CrzgnsQq7F`).
- **Official claim card:** `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2605.06466.json`
- **Paper location:** Table 1, page 7 (unrounded full version with all 31 baseline variants in Appendix Table S.1, page 30; PCA visualization in Figure 3, page 7; setup in Appendix D.2.1).
- **Official claim statement:**
  > On 240 synthetic graphs (10–29 nodes) from four random-graph models (ER, RP, SBM, RG), shortest-path diversity curves reach a silhouette score of **0.42 ± 0.03** for the true model labels, compared with **0.28 ± 0.04** for the best baseline (shortest-path graph kernel) and **0.11 or less** for NetLSD, FEATHER, SpectralZoo, TopER, PH Vietoris-Rips and the WL optimal-assignment kernel.
- **Official task requirement:** Generate the paper's 240 graphs from ER, RP, SBM, and RG models, compute shortest-path diversity curves and matched baseline representations, then compare label-based silhouette scores using 100 half-dataset resamples.
- **Official falsification criterion:**
  > On a regenerated dataset with the stated parameters, the diversity-curve silhouette score is not above the best baseline's (in particular the shortest-path kernel's) by more than the resample std, or it falls below **0.35**.

---

## 2. Paper-Reported Targets

### Table 1 (Main Paper, p. 7) & Unrounded Table S.1 (Appendix D.2.1, p. 30)

Dataset: 240 graphs — 3 graphs per node cardinality $n \in \{10, \dots, 29\}$ across 4 families:
1. **ER:** `nx.erdos_renyi_graph(n, p=0.75)`
2. **RP (`RPG`):** 3 communities ($\lfloor n/3 \rfloor, \lfloor n/3 \rfloor$, remainder), $p_{\text{in}} = 0.9$, $p_{\text{out}} = 0.1$
3. **SBM:** 4 communities ($\lfloor n/4 \rfloor \times 3$, remainder), $p_{\text{in}} = 0.8$, $p_{\text{out}} = 0.05$
4. **RG:** `nx.random_geometric_graph(n, radius=0.25)` in the unit square

| Method (Table 1) | Paper Table 1 Acc. | Paper Table 1 Silh. | Paper Table S.1 Acc. | Paper Table S.1 Silh. |
|---|---:|---:|---:|---:|
| **Diversity Curves (ours)** (`Shortest Path`) | **0.90 ± 0.06** | **0.42 ± 0.03** | **0.904 ± 0.059** | **0.423 ± 0.034** |
| Kernel WL Opt. Assig. | 0.90 ± 0.05 | 0.02 ± 0.00 | 0.900 ± 0.046 | 0.019 ± 0.004 |
| Kernel Shortest Path | 0.77 ± 0.07 | 0.28 ± 0.04 | 0.771 ± 0.073 | 0.284 ± 0.044 |
| TopER (`TopER All Filtrations`) | 0.70 ± 0.10 | -0.06 ± 0.02 | 0.700 ± 0.096 | -0.055 ± 0.020 |
| NetLSD | 0.90 ± 0.03 | 0.06 ± 0.04 | 0.900 ± 0.033 | 0.055 ± 0.038 |
| FEATHER | 0.75 ± 0.09 | 0.11 ± 0.02 | 0.750 ± 0.091 | 0.108 ± 0.023 |
| SpectralZoo | 0.72 ± 0.09 | 0.05 ± 0.03 | 0.721 ± 0.088 | 0.050 ± 0.031 |
| PH Vietoris–Rips | 0.78 ± 0.07 | -0.01 ± 0.03 | 0.783 ± 0.067 | -0.010 ± 0.031 |

All 31 rows of Table S.1 (including `Shortest Path PCA`, `Spread Function Shortest Path`, `Graph2Vec`, `Kernel Core Framework`, `Kernel WL`, `Kernel Pyramid Match`, `Kernel Neighbourhood Hash`, MDS projections, all 6 TopER filtrations, and all 6 PH filtrations) are recorded in [experiments.json](./configs/experiments.json) and compared automatically.

---

## 3. Author Code, Provenance & Pinned Revisions

- **Official repository:** `https://github.com/aidos-lab/diversity_curves`
  - Pinned commit: `636b834ac5a70b923472600153cb5d863e83c512` (the exact commit cited on the official claim card; subsequent commits `8090865` and `dae5d89` only add citation/badges to `README.md`).
  - Entry point for Table 1 / Table S.1: `python -m simulations.sim_distributions`.
- **Upstream git dependency:** `https://github.com/aidos-lab/magnipy` (branch `magnitude_computations`)
  - Pinned commit: `006af508f706a1bb1fdbb74c67ce691ea0772f03`.
- **External data:** None required. All 240 graphs are synthetically generated in-code via NetworkX (`np.random.seed(43)`, `random.seed(314)` per model in `diversity_curves/simulate.py`).

---

## 4. Execution Platform, Pinned Environment & Known Deviations

- **Compute platform:** Local Linux x86_64 Docker container (`env/Dockerfile`, based on `python:3.10-slim`), CPU-only.
  - Hardware deviation vs. paper: Authors ran on 2× AMD EPYC 7763 CPUs with 1 TiB DRAM (Appendix B.2 explicitly states a personal computer is sufficient). We run in a local Linux Docker container on an Intel Core i7-13850HX host and capture exact container OS/CPU/RAM/`pip freeze` in `env/hardware_manifest.json`.
- **Resolved 4-way PyPI dependency conflict (upstream has no `uv.lock`):**
  1. `giotto-tda==0.6.0` is pinned instead of `0.6.2` because `0.6.2` pins `scikit-learn==1.3.2`, conflicting with both `magnipy` (`scikit-learn>=1.4.1.post1`) and the paper's stated `scikit-learn==1.5.2` (Appendix D.2.1). `giotto-tda==0.6.0` requires Python 3.10 (`cp310` wheels).
  2. `scipy==1.13.0` and `numpy==1.26.4` simultaneously satisfy `magnipy` (`scipy==1.13.0`), `GraphRicciCurvature==0.5.3.2` (`scipy<=1.13.1`, pulled by `toper==1.0.3`), `gensim` (`scipy<1.14`, used by `karateclub.Graph2Vec`), `grakel==0.1.11`, and `giotto-tda==0.6.0`.
  3. `karateclub==1.3.3` (sdist-only) declares `numpy<1.23.0`, `networkx<2.7`, and `pandas<=1.3.5`, conflicting with `networkx>=3.4.2` and `toper>=1.0.3`. We install all compatible runtime dependencies first (`networkx==3.4.2`, `gensim`, `python-louvain`, `pygsp`, `python-Levenshtein`, `decorator`, `tqdm`, `six`, `pytest-runner`) and install `karateclub==1.3.3 --no-deps --no-build-isolation`. (Verified in smoke test; fallback: isolated `karateclub` venv if any estimator errors under NetworkX 3.4.2.)
  4. Unused heavy packages from other paper sections (`torch-geometric`, `torch-cluster`, `pyfqmr`, `pyvista`, `geosketch`, `scanpy`, `leidenalg`, `openpyxl`, `brec`) are omitted from the Table 1 container; CPU-only `torch` is installed to satisfy `magnipy`'s top-level import.
- **Documented minimal third-party patch (`patches/toper-1.0.3-threshold-reduction.patch`):**
  - On the full 240-graph dataset (first observed in failed run `logs/20261208T173700Z_primary.log`), `toper==1.0.3` (the only PyPI release; upstream `AstritTola/TopER` commit `f363201`) raises `TypeError: reduce_list() missing 1 required positional argument: 'num_segm'` in `toper/threshold_reduction.py` line 20 whenever `len(thresholds) > max_len` (501), because `reduce_thresholds(thresholds, max_len=501)` calls `reduce_list(thresholds)` without forwarding `max_len`.
  - We apply a 1-line fix (`reduce_list(thresholds, max_len)`) solely to third-party `toper==1.0.3` during Docker image build, leaving `aidos-lab/diversity_curves` 100% unmodified.
- **Documented upstream bug (NOT patched for primary run):**
  - `diversity_curves/utils.py` (`make_splits`, lines 53–61): when `groups is not None` and `inner_k is None`, `GroupShuffleSplit.split(train_ok_split, ...)` returns positional indices (`0..len(train_ok_split)-1`) rather than elements of `train_ok_split`, but line 59 stores `train_i_split` directly instead of `train_ok_split[train_i_split]`. This causes train/test index overlap in `knn_classifier` (affecting Table 1/S.1 Accuracy), while **not** affecting Silhouette Score or any clustering metric.
  - Handling: Primary reproduction runs **completely unmodified** upstream code (`636b834`). A separate diagnostic (`--profile sensitivity`) compares unmodified vs. leakage-fixed CV accuracy side-by-side and reports exact per-fold overlap counts.

---

## 5. Pre-Registered Run Sequence & Verification Plan

1. **Automated unit tests (`pytest tests/` inside Docker):**
   - Independently verify spread Eq. (1) against analytical Appendix C values ($C_6$, $C_3 \sqcup C_3$, house graph, diamond graph, isolated components, $K_c^c$, single-edge collapse Theorem 2).
   - Verify agreement (`< 1e-10`) between our independent spread function and `magnipy`/`diversity_curves`.
   - Verify upsampling/downsampling cardinality invariants, kernel distance `-K + max(K)`, 100 × 50% resample silhouette calculation, and the `make_splits` overlap bug.
2. **Smoke test (`--profile smoke`):**
   - Run unmodified `simulations.sim_distributions --ngraphs 2 --nrange 10 20 --nsteps 1` (80 graphs, 10 node sizes, exercises `StratifiedGroupKFold` and every single baseline). Confirm zero crashes, zero unexpected NaNs, and clean CSV/plot outputs.
3. **Primary Table 1 & Table S.1 run (`--profile primary`):**
   - Run unmodified `simulations.sim_distributions --ngraphs 3 --nrange 10 30 --nsteps 1` (exact 240-graph configuration from the paper).
   - Archive raw `res_df.csv`, `n_nodes.csv`, PCA plots, graph dataset SHA-256 summary, and complete immutable stdout/stderr log.
4. **Falsification & CV leakage diagnostics (`--profile sensitivity`):**
   - **10-seed regenerated datasets (`seeds 0..9`):** Independently regenerate 10 fresh 240-graph datasets with the paper's exact parameters (bypassing `simulate_graphs_kwargs`'s hardcoded seed reset) and evaluate Diversity Curves + all 7 Table 1 baselines on all 100 half-dataset resamples per seed. Report **every** seed.
   - **CV leakage diagnostic:** Evaluate unmodified upstream `make_splits` vs. leakage-fixed `make_splits` on all 8 Table 1 methods on the primary 240-graph dataset.
5. **Summary, figures, verdict & PII audit (`scripts/summarize_results.py`, `scripts/scrub_pii.py`):**
   - Produce Table 1 and Table S.1 comparisons, figures, `verdict_summary.json`, and verify zero secrets/PII/home-folder paths across all files.

---

## 6. Comparison Criteria & Verdict Rules

- **Primary claim criterion (explicitly defined by the official claim card):**
  1. Primary run agrees closely with Table 1: shortest-path diversity curves silhouette score near **0.42 ± 0.03** (and Table S.1 **0.423 ± 0.034**), strictly above the best baseline (`Kernel Shortest Path`, paper **0.28 ± 0.04**) by more than the resample std, and all other Table 1 baselines at/near **≤ 0.11**.
  2. Across regenerated datasets (10 independent seeds), diversity curves maintain silhouette score **≥ 0.35** and exceed the best baseline by more than the resample std.
- **Verdict assignment:**
  - `verified`: Primary unmodified run and regenerated-dataset sensitivity runs both satisfy the claim and falsification bounds, with clear reporting of any variance and the separate `make_splits` Accuracy caveat.
  - `falsified`: Controlled execution on regenerated datasets with the stated parameters fails the official falsification condition (diversity-curve silhouette `< 0.35` or not exceeding best baseline by more than resample std), after ruling out environment/reproduction bugs.
  - `inconclusive`: Blocked dependencies, failed baselines, or unresolved variance prevent a sound conclusion.
