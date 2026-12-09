---
title: Diversity Curves (2605.06466) Reproduction
emoji: 📊
colorFrom: gray
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Verified Diversity Curves Table 1 repro (arXiv:2605.06466)
tags:
  - neurips-2026
  - reproducibility
  - graph-ml
  - arxiv:2605.06466
---

# Reproduction: *Diversity Curves for Graph Representation Learning* (`arXiv:2605.06466`)

**Event:** [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro)  
**Verdict:** `verified` (primary unmodified Table 1/S.1 matches all 8 Table 1 rows to 3 decimal places; 10/10 independently regenerated 240-graph datasets pass the official falsification criterion)  
**Execution Platform:** Local Docker (`python:3.10-slim` / Python 3.10.22, Linux x86_64, CPU-only)

### Published Hugging Face Artifacts
- **Reproduction Space:** [johnlmao/neurips26-repro-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-repro-2605-06466)
- **Interactive Explainer Space (Best Explainer entry):** [johnlmao/neurips26-explainer-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466)
- **Agent Trace Dataset (`format:agent-traces`):** [johnlmao/neurips26-trace-2605-06466](https://huggingface.co/datasets/johnlmao/neurips26-trace-2605-06466)

## Official Claim & Verdict Summary
- **Claim Card:** [`2605.06466.json`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2605.06466.json)
- **Paper:** [arXiv:2605.06466v2](https://arxiv.org/abs/2605.06466v2) (NeurIPS 2026, OpenReview `CrzgnsQq7F`)
- **Target:** Table 1 (p. 7) & Table S.1 (p. 30) — Silhouette Score and kNN Accuracy across 240 synthetic graphs ($n \in \{10,\dots,29\}$, 4 families: ER, RP, SBM, RG) over 100 random 50% resamples.
- **Official Code (pinned):**
  - `aidos-lab/diversity_curves` @ `636b834ac5a70b923472600153cb5d863e83c512` (unmodified)
  - `aidos-lab/magnipy` (`magnitude_computations`) @ `006af508f706a1bb1fdbb74c67ce691ea0772f03` (unmodified)
  - Minimal third-party patch: [`patches/toper-1.0.3-threshold-reduction.patch`](./patches/toper-1.0.3-threshold-reduction.patch) fixes a missing `max_len` argument in `toper==1.0.3`'s `reduce_thresholds` (`TypeError` triggered when popularity thresholds exceed 501; failed run preserved in `logs/20261208T173700Z_primary.log`).

### Table 1: Paper vs. Observed (Primary Unmodified Upstream Run, 240 Graphs, 211.6 s)

| Method | Paper Table 1 Silh. | Paper Table S.1 Silh. | Observed Silh. | Paper Table S.1 Acc. | Observed Acc. |
|---|---:|---:|---:|---:|---:|
| **Diversity Curves (ours)** | **0.42 ± 0.03** | **0.423 ± 0.034** | **0.423 ± 0.034** | **0.904 ± 0.059** | **0.904 ± 0.059** |
| Kernel Shortest Path | 0.28 ± 0.04 | 0.284 ± 0.044 | 0.284 ± 0.044 | 0.771 ± 0.073 | 0.771 ± 0.073 |
| FEATHER | 0.11 ± 0.02 | 0.108 ± 0.023 | 0.108 ± 0.023 | 0.750 ± 0.091 | 0.750 ± 0.091 |
| NetLSD | 0.06 ± 0.04 | 0.055 ± 0.038 | 0.055 ± 0.038 | 0.900 ± 0.033 | 0.900 ± 0.033 |
| SpectralZoo | 0.05 ± 0.03 | 0.050 ± 0.031 | 0.050 ± 0.031 | 0.721 ± 0.088 | 0.721 ± 0.087 |
| Kernel WL Opt. Assig. | 0.02 ± 0.00 | 0.019 ± 0.004 | 0.019 ± 0.004 | 0.900 ± 0.046 | 0.900 ± 0.046 |
| PH Vietoris–Rips | -0.01 ± 0.03 | -0.010 ± 0.031 | -0.010 ± 0.031 | 0.783 ± 0.067 | 0.783 ± 0.067 |
| TopER (`TopER All`) | -0.06 ± 0.02 | -0.055 ± 0.020 | -0.055 ± 0.020 | 0.700 ± 0.096 | 0.700 ± 0.096 |

### Official Falsification Test (10 Independently Regenerated 240-Graph Datasets, Seeds 0–9)
- **Pass rate:** **10/10** seeds pass both criteria (Diversity Curves silhouette ≥ 0.35 and margin over best baseline > max & combined resample std).
- **Diversity Curves silhouette across 10 seeds:** **0.462 ± 0.019** (range `0.436`–`0.492`).
- **Best baseline (`Kernel Shortest Path`) across 10 seeds:** **0.308 ± 0.019** (range `0.272`–`0.329`).
- **Margin:** **+0.154** mean (range `+0.129` to `+0.165`). Note: on some seeds `FEATHER` reaches `0.111–0.131` and `NetLSD` reaches `0.132` (Seed 3), slightly above the single-dataset `0.11` figure cited for the paper's seed.

### Upstream Code Caveat (Accuracy Column Only — Zero Effect on Official Silhouette Claim)
- Unmodified `diversity_curves/utils.py` (`make_splits`, lines 53–61) passes raw positional indices from `GroupShuffleSplit` (`0..215`) directly as training indices instead of indexing `train_ok_split[...]`, leaking **189/240** test evaluations (**78.8%** per fold) into training and dropping indices `216..239`.
- **Silhouette Score and all clustering metrics are completely unaffected.** Under leakage-fixed clean 10-fold `StratifiedGroupKFold`, Diversity Curves retains **0.896 ± 0.043** accuracy (vs. `0.904` leaked), while `Kernel WL Opt. Assig.` drops from `0.900` to `0.863 ± 0.075` and `TopER` drops from `0.700` to `0.662 ± 0.098`.

See [PROTOCOL.md](./PROTOCOL.md) and [results/summary_report.md](./results/summary_report.md) for complete protocol details, all 31 Table S.1 rows, and generated figures.

## Interactive Explainer (`explainer/` — Best Explainer Entry)

**Live Space:** [https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466)

A zero-dependency, single-screen static web explainer (`sdk: static`) accompanies this reproduction under [`explainer/`](./explainer/README.md). All graph generation, shortest-path spread (Eq. 1), non-adjacent edge contraction, balanced node upsampling, $R = 3$ diversity curves, and Appendix C.5 expressivity counterexamples run live in the browser (`explainer/math.js`), cross-checked to `< 1e-12` against NumPy/NetworkX.

### Previews

| Overview — Premise, Table 1 Results & Verdict | 1 · Size Trap — Uncoarsened Spread Function Drift |
|---|---|
| ![Overview](./explainer/screenshots/overview.png) | ![Size Trap](./explainer/screenshots/size-trap.png) |

| 2 · Spread — Editable Graph & Effective Node Weights | 3 · Diversity Curve — Live Coarsening / Upsampling |
|---|---|
| ![Spread](./explainer/screenshots/spread.png) | ![Diversity Curve](./explainer/screenshots/diversity-curve.png) |

| 4 · Expressivity — Theorem 3 & Proposition 3 Decks | Glossary — Searchable Terms, Acronyms & Baselines |
|---|---|
| ![Expressivity](./explainer/screenshots/expressivity.png) | ![Glossary](./explainer/screenshots/glossary.png) |

### Running the Explainer Locally

No build step or backend server is required—serve `explainer/` over any static HTTP server (needed so ES modules load cleanly):

```powershell
# Start a local static server from inside the explainer directory
cd explainer
python -m http.server 8765 --bind 127.0.0.1
# Open http://127.0.0.1:8765/ in your browser
# Use keyboard shortcuts 0–5 or Left/Right arrows to switch tabs
```

Run the automated JS math verification tests (requires Node.js 18+):

```powershell
node explainer\test_math.mjs
```

Live on Hugging Face Static Spaces at [johnlmao/neurips26-explainer-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466) (alongside the full reproduction Space [johnlmao/neurips26-repro-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-repro-2605-06466)).

## Quickstart (Docker)

```powershell
# 1. Build the pinned Docker image
docker build -f env\Dockerfile -t diversity-curves-repro:2605.06466 .

# 2. Run unit tests + smoke + primary Table 1/S.1 + 10-seed sensitivity & CV leakage diagnostics + summary
python scripts\run_all.py --profile full

# Or run individual profiles:
python scripts\run_all.py --profile test
python scripts\run_all.py --profile smoke
python scripts\run_all.py --profile primary
python scripts\run_all.py --profile sensitivity
python scripts\run_all.py --profile summarize
```

## Directory Layout
- `index.html` — Static Space landing page summarizing Table 1 results, figures, and quickstart links
- `results.json` — Machine-readable summary of paper vs. observed Table 1 and 10-seed results
- `PROTOCOL.md` — Pre-registered claim, paper targets, pinned SHAs, deviations, and comparison criteria
- `configs/experiments.json` — Structured Table 1 / Table S.1 targets and run profiles
- `env/` — Pinned `Dockerfile`, `requirements-table1.txt`, and captured container `hardware_manifest.json`
- `scripts/` — End-to-end Docker entrypoint (`run_all.py`), Table 1 runner (`run_table1.py`), sensitivity/leakage diagnostics (`run_diagnostics.py`), independent metric checks (`metrics.py`), summarizer/plotter (`summarize_results.py`), and PII scanner (`scrub_pii.py`)
- `tests/` — Focused automated unit tests
- `logs/` — Complete immutable stdout/stderr logs (including any failed runs) and `runs_manifest.jsonl`
- `results/` — Paper-vs-observed CSV/Markdown tables, figures, and `verdict_summary.json`
- `artifacts/` — Raw upstream outputs (`res_df.csv`, `n_nodes.csv`, PCA plots) and dataset fingerprint
- `traces/` — Agent trace documentation and link to public Hub trace dataset (`johnlmao/neurips26-trace-2605-06466`)
- `explainer/` — Self-contained static HTML/SVG/JS **Best Explainer** Space (`sdk: static`); live at [johnlmao/neurips26-explainer-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466) and documented in [explainer/README.md](./explainer/README.md)
