# Pre-Registered Reproduction Protocol — ACC++ (`arXiv:2602.13483`)

**Status:** Pre-registered before running any experiment (Dec 7, 2026).

---

## 1. Paper & Official Claim Definition

- **Title:** *Finding Interpretable Prompt-Specific Circuits in Language Models*
- **Authors:** Gabriel Franco, Lucas M. Tassis, Azalea Rohr, Mark Crovella (Boston University)
- **Paper versions:**
  - Official claim card references **v2** (`https://arxiv.org/abs/2602.13483v2`, 13 May 2026).
  - Latest camera-ready NeurIPS 2026 version is **v3** (`https://arxiv.org/abs/2602.13483v3`, 26 Nov 2026).
  - Direct diff of LaTeX sources (`v2` vs `v3`) confirmed **Table 1 numbers and the ACC++ algorithm are identical**; `v3` unblinds the authors' official GitHub repository in Section 1.
- **Official claim card:** `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.13483.json`
- **Paper location:** Table 1 (page 5); supporting Appendix E Figures 18, 19, 23 in `v2` (Figures 12–14, 18 in `v3`).
- **Official claim statement:**
  > Under the same tracing setup, ACC++ circuits for IOI in GPT-2 Small have 85 ± 1 nodes and 154 ± 3 edges versus 205 ± 2 nodes and 639 ± 9 edges for ACC, and across all 8 task/model settings ACC++ circuits are smaller (about 1.8× to 15× fewer nodes and 2× to over 100× fewer edges; the paper summarizes this as 2× to 10× smaller), while keeping precision/recall against reference circuits comparable to ACC.
- **Official task requirement:** Start with GPT-2 Small IOI as an explicitly partial profile. The full Table 1 claim requires all 8 matched task/model settings, graph sizes, and reference-circuit precision/recall/F1 under the paper's tracing thresholds.
- **Official falsification criterion:** Claim is falsified if ACC++ under the setup of Franco & Crovella (2025) gives GPT-2 Small IOI circuits not substantially smaller than ACC's (e.g., node ratio < 1.5×, or edges within a few standard errors), or the smaller ACC++ circuits lose clearly more precision/recall/F1 against the reference IOI circuit than ACC does.

---

## 2. Paper-Reported Targets

### Table 1: Traced Graph Sizes (mean ± standard error across valid prompts)

| Task | Model | $N_{\text{gen}}$ (seed 0) | Expected $N_{\text{traced}}$ (from ACC `graphs_unification.py`) | ACC Nodes | ACC++ Nodes | ACC Edges | ACC++ Edges |
|---|---|---:|---:|---:|---:|---:|---:|
| IOI | `gemma-2-2b` | 256 | 206 | 688 ± 12 | 87 ± 3 | 7086 ± 200 | 215 ± 11 |
| IOI | `gpt2-small` | 256 | 230 | 205 ± 2 | 85 ± 1 | 639 ± 9 | 154 ± 3 |
| IOI | `EleutherAI/pythia-160m` | 256 | 159 | 123 ± 2 | 76 ± 1 | 354 ± 8 | 147 ± 4 |
| GP | `gemma-2-2b` | 100 | 94 | 121 ± 20 | 8 ± 0 | 806 ± 159 | 7 ± 1 |
| GP | `gpt2-small` | 100 | 100 | 114 ± 3 | 27 ± 1 | 263 ± 10 | 28 ± 1 |
| GP | `EleutherAI/pythia-160m` | 100 | 99 | 63 ± 3 | 33 ± 2 | 132 ± 8 | 52 ± 4 |
| GT | `gpt2-small` | 256 | 166 | 176 ± 3 | 45 ± 1 | 594 ± 12 | 81 ± 2 |
| GT | `EleutherAI/pythia-160m` | 256 | 39 | 78 ± 4 | 43 ± 5 | 177 ± 13 | 88 ± 12 |

### Figure 23 (Appendix E `circuit_comparison.pdf`): Reference-Circuit Precision / Recall / F1

Exact vector-extracted paper values:
- **`gpt2-small` / IOI** (vs. Path Patching, 26 heads): ACC `P=0.5758, R=0.7308, F1=0.6441`; ACC++ `P=0.5588, R=0.7308, F1=0.6333`.
- **`pythia-160m` / IOI** (vs. EAP-IG, 14 heads): ACC `P=0.3056, R=0.7857, F1=0.4400`; ACC++ `P=0.2703, R=0.7143, F1=0.3922`.
- **`gpt2-small` / GP** (vs. ACDC, 16 components): ACC `P=0.4138, R=0.7500, F1=0.5333`; ACC++ `P=0.4000, R=0.7500, F1=0.5217`.
- **`gpt2-small` / GT** (vs. Path Patching, 12 components): ACC `P=0.4000, R=1.0000, F1=0.5714`; ACC++ `P=0.3750, R=1.0000, F1=0.5455`.

---

## 3. Author Code & Provenance

- **ACC++ repository:** `https://github.com/gaabrielfranco/finding-interpretable-circuits`
  - Pinned commit: `f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559`
  - Vendored `accpp_tracer` version: `0.1.5` (`lib/accpp_tracer/`)
- **ACC baseline repository (NeurIPS 2025):** `https://github.com/gaabrielfranco/pinpointing-attention-causal-communication`
  - Pinned commit: `2a33ff5a878d03cec5efa4986f9db706d397091b`
- **Model checkpoints (Hugging Face via TransformerLens):**
  - `gpt2-small` (OpenAI GPT-2 Small, 124M, open)
  - `EleutherAI/pythia-160m` (160M, open)
  - `google/gemma-2-2b` (`gemma-2-2b` in TransformerLens, 2.6B, gated — access approved for `johnlmao`)
- **Datasets:** Generated deterministically in-code by both repos (`IOIDataset(..., prompt_type="mixed", seed=0)`, `YearDataset(..., balanced=True, eos=True, random_seed=0)`, `GenderedPronoun(...)` with 100 fixed templates). No external data downloads needed beyond model tokenizers/weights.

---

## 4. Execution Platform, Environments & Known Deviations

- **Compute platform:** Modal cloud Linux containers (Python `3.10.17`, Debian slim).
  - Hardware deviation vs. paper: Authors ran ACC vs. ACC++ comparisons on an M4 Mac with 128 GB unified memory (MPS/CPU). We run on Modal Linux x86_64 CPU and NVIDIA GPU (`L4` / `A100-80GB`) containers with `NVIDIA_TF32_OVERRIDE=0` (full FP32 precision, matching `accpp_tracer/circuit.py`'s TF32 guard).
- **Isolated pinned environments:**
  - `env/requirements-accpp.txt`: exact pins from `finding-interpretable-circuits/requirements.txt` (`torch==2.6.0`, `transformer-lens==2.17.0`, `transformers==4.52.1`, `numpy==1.26.4`) + `pip install -e lib/accpp_tracer --no-deps`.
    - *Open check resolved during smoke test:* Upstream `pyproject.toml` pins `transformer-lens==2.16.1` while `requirements.txt` pins `2.17.0`. We start with `requirements.txt` (`2.17.0`, explicitly flagged by the authors for exact numerical reproducibility) and record whether `2.16.1` differs if any numerical drift appears.
  - `env/requirements-acc.txt`: exact pins from `pinpointing-attention-causal-communication/requirements.txt` (`torch==2.7.0`, `transformer-lens==2.15.4`, `transformers==4.52.1`, `numpy==1.26.4`).
- **Documented upstream bugs & minimal runtime workarounds (zero changes to core algorithm math):**
  1. `pinpointing-attention-causal-communication/compute_all_omega_svd_pythia.py` line 80 omits `.cpu()` on `model.b_K` when CUDA is available → we run `compute_all_omega_svd_pythia.py` on a CPU-only Modal container (`device="cpu"`), avoiding any patch to the file.
  2. `pinpointing-attention-causal-communication/compute_all_omega_svd_gemma.py` writes `matrices_{layer}.hdf5` to cwd instead of `gemma-2-2b-omega/` → we set cwd to `gemma-2-2b-omega/` when invoking it.
  3. `finding-interpretable-circuits/experiments/run_interventions_pipeline.sh` uses `-th 0.1` for ACC++, whereas ACC uses `-th 0.2`. We evaluate **both** thresholds (and save the full threshold sweep `0.00..1.00`) so there is no cherry-picking or hidden tuning.
  4. `finding-interpretable-circuits/experiments/compare_acc_accpp.py` plots mean ± SD and does not emit Table 1 mean ± SE; our `scripts/summarize_results.py` computes mean ± SE, mean ± SD, $N_{\text{traced}}$, ratios, and regenerated figures cleanly from the exact `.graphml` outputs without altering upstream code.
  5. `finding-interpretable-circuits/experiments/plot_circuit_comparison.py` has a loop-variable leak on `gp`/`gt` subplots; `scripts/summarize_results.py` generates the corrected combined plot directly from the upstream `circuit_comparison.py` CSV outputs.

---

## 5. Run Sequence & Verification Plan

1. **Automated unit tests (`pytest tests/`):** Verify metric/SE/SD/ratio math, P/R/F1 calculations against known Figure 23 set cardinalities, unified bilinear QK equivalence, and softmax IG completeness.
2. **Smoke test (`--profile smoke`):** `gpt2-small` IOI, `n=8`, `seed=0` for both ACC and ACC++ on Modal. Verify container builds, HF download, TF32=0, non-empty GraphML outputs, and per-prompt runtime.
3. **Partial profile (`--profile partial`):** `gpt2-small` IOI, `n=256`, `seed=0` (ACC + ACC++ tracing + Appendix E interventions + `circuit_comparison.py`).
4. **Remaining 5 non-Gemma settings (`--profile non_gemma`):** `gpt2-small` GP/GT + `EleutherAI/pythia-160m` IOI/GP/GT (ACC Omega SVD + ACC/ACC++ tracing + remaining 3 Figure 23 P/R/F1 pipelines).
5. **Gemma-2 2B settings (`--profile gemma`):** `gemma-2-2b` IOI (`n=256`) and GP (`n=100`) — ACC++ on Modal A100-80GB (batched), ACC Omega SVD parallelized across 26 CPU containers (`.map(range(26))`) + batched ACC tracing with `-le`.
6. **Aggregation, verdict & hygiene (`scripts/summarize_results.py`, `scripts/scrub_pii.py`):** Produce final tables, plots, hardware manifest, complete log archive, PII audit, and verdict (`verified` / `falsified` / `inconclusive`).

---

## 6. Comparison Criterion

The paper does not specify a formal numerical tolerance beyond reporting mean ± SE (Table 1) and single-point Precision/Recall/F1 values (Figure 23), while the official claim card gives explicit falsification thresholds (GPT-2 Small IOI node ratio < 1.5×, edges within a few SE, or clearly worse reference-circuit P/R/F1 than ACC). We will evaluate:
1. **Exact/near-exact numerical agreement:** Check observed `mean ± SE` against paper `mean ± SE` (reporting absolute diff, relative %, and difference in units of combined SE) across all 8 settings, plus exact `N_traced` match.
2. **Qualitative & ratio agreement:** Confirm ACC++ is strictly smaller in nodes and edges across all 8 settings (expected ~1.6×–15× fewer nodes and ~2×–115× fewer edges).
3. **Circuit quality preservation:** Confirm ACC++ Precision, Recall, and F1 match Figure 23 closely and remain comparable to ACC across all 4 reference-circuit settings.
4. **Honesty on limitations:** Any setting that cannot complete (or shows hardware/version drift) will be explicitly documented with full logs; incomplete coverage will not be claimed as full verification.
