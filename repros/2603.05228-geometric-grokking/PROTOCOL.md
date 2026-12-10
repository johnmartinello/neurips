# Pre-Registered Reproduction Protocol — *The Geometric Inductive Bias of Grokking* (`arXiv:2603.05228`)

**Status:** Pre-registered on Dec 9, 2026, **before any experiment was run**. No training run, smoke test, or benchmark has been executed for this paper yet. Everything in §4–§7 is a plan, not a result. **Amendment A1 (§10), also made before any run, moves execution to local Docker and fixes the remaining operational details; where A1 and §4–§7 differ, A1 applies.**

---

## 1. Paper & Official Claim Definition

- **Title:** *The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology*
- **Author:** Alper Yıldırım (independent researcher)
- **Version:** `arXiv:2603.05228v3` (May 4, 2026; 25 pages; CC BY 4.0). Earlier versions: v1 (Mar 5, 2026) and v2 (Mar 10, 2026; errata on sphere naming and a Table 1 rerun).
  - v3 PDF SHA-256: `d01d1eb59942e9c2ec27c23bb50ed8ca72780465ce63a4ef5d8ce36bde8279cf` (1,725,040 bytes)
  - v3 TeX source (`arxiv.org/src/2603.05228v3`) SHA-256: `53ce5c3fb53237cf3b4fbeb15379181ca86abe72c0044f7ebb13a41f4c107dd5`
- **Official claim card:** `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2603.05228.json` (claim-list Space revision `7f8d16cd29c94c37103bc2b27519541e60d62792`, last modified 2026-11-30)
- **Claim (verbatim):**
  > Reproduce whether removing data-dependent attention routing permits direct modular-addition generalization, retaining the spherical-with-decay failure and timing limitations.
- **Task (verbatim):** "Validate a faithful routing ablation with transparent peak and learning-curve evidence."
- **Metric (verbatim):** "Independently compute exact held-out accuracy and per-seed peak within the fixed horizon, with explicit logged checkpoint grid. Separately measure aligned train/test onset curves for the no-delay interpretation. Do not equate the average of per-run peaks with final accuracy or a preselected checkpoint's accuracy."
- **Counts as reproduced if (verbatim):** "Blocked pending historical head/configuration provenance and matched-control/learning-curve protocol. Future acceptance requires independently reproduced peak/success evidence and separately justified timing observations, not a screenshot or a generic uniform-softmax unit test."
- **Paper locations (v3 PDF):** Table 3 (§4.2, p. 11; LaTeX label `tab:zero_attention_results`); Figure 2 (p. 12, seed 2); method §3.3 and Eq. (6) (p. 7); hyperparameters in Appendix A.1–A.2 (p. 21).

## 2. Paper-Reported Targets

### Table 3 (p. 11) — Uniform Attention Ablation, $\mathbb{Z}_{113}$ addition, 10 seeds, 20,000 epochs

| Row label in paper | Mean peak test acc. | Max peak test acc. | Seeds reaching 100% |
|---|---:|---:|---:|
| LayerNorm Baseline (WD=1.0) | 100.00% | 100.00% | 10 / 10 |
| Bounded Sphere ($\lambda=1.0$) | 97.65% | 100.00% | 6 / 10 |
| Bounded Sphere ($\lambda=0.0$) | 100.00% | 100.00% | 10 / 10 |

- Row labels were taken from the TeX source; the arXiv HTML rendering drops them.
- For the $\lambda=1.0$ row, the four seeds that did not reach 100% must average a 94.125% peak.

### Figure 2 (p. 12) — seed 2 train/test accuracy, logged every 1,000 epochs

- The paper says panels (a) LayerNorm and (c) Bounded Sphere $\lambda=0$ show "an immediate, concurrent rise in training and test accuracy". It says panel (b) Bounded Sphere $\lambda=1$ is "markedly unstable … resulting in delayed generalization".
- Approximate key features (visual reads, ±0.03) are recorded in [`configs/experiments.json`](./configs/experiments.json). They are for qualitative comparison only.
- In panel (a), train accuracy is ≈0.99 at epoch 2,000 while test accuracy is ≈0.31; test accuracy reaches ≈1.0 only around epoch 9,000. Test accuracy starts rising early but completes well after training does. This is why the claim card asks for separately justified timing evidence.

### Text claims tied to Table 3 (§4.2)

- "…achieves 100% peak test accuracy across all 10 independent seeds, entirely bypassing the prolonged grokking plateau."
- "The Bounded Sphere ($\lambda=0.0$) likewise maintains 100% success under uniform attention."

## 3. Provenance Audit (paper ↔ code), performed Dec 9, 2026

**Authors' repository:** `https://github.com/AlperYildirim1/geometric-grokking`, at the claim-card-pinned commit `a73f13ec9c5b5af6b8abee796956b0a52927e76a` ("camera-ready", 2026-10-30, i.e. after v3).

**Source of Table 3:** `Final_No_attention_all_models.ipynb` at the repository root.

- Git blob `db80608799537b5ceb07c6b0cbc82e61496a5231`; raw-blob SHA-256 `c02ff7995e7532012a1b144041cad96c904ce582588406ad1c99f5cd0bcc6605` (12,721 bytes).
- The file was last changed on 2026-03-05 in commit `d7d7588`, the day v1 was submitted.
- Its code cells are identical to `Camera-ready/notebooks/original/Final_No_attention_all_models.ipynb`, where outputs and metadata are cleared.
- The camera-ready README calls `notebooks/original/` "historical code, not asserted to reproduce the revised paper without configuration changes".
- The notebook metadata records the Colab GPU type as **L4**, on a high-memory runtime.

| Item | Paper (v3) | Code that generated Table 3 | Consequence |
|---|---|---|---|
| Learning rate | Not stated for Table 3 (App. A.2 lists 1e-4 and 6e-4) | `LR = 1e-4` | Resolved by the code |
| Horizon | 20,000 epochs (§4.2) | `EPOCHS = 20000` | Match |
| Optimizer | AdamW, $\beta_2=0.98$ for Intervention B (App. A.2) | `AdamW(lr, weight_decay, betas=(0.9, 0.98))`; full batch; no clipping; no schedule | Match. Differs from Table 1 ($\beta_2=0.999$), so Tables 1 and 3 are **not** a matched pair |
| Weight decay | LayerNorm 1.0; sphere 1.0 / 0.0 | `layernorm` 1.0; `spherical_wd` 1.0; `spherical_nowd` 0.0 | Match |
| Seeds and split | "10 random seeds"; 30% / 70% split | Seeds 1–10. The split is re-drawn per seed: `random.Random(seed).shuffle` over all 12,769 pairs, then the first 3,830 pairs train and the remaining 8,939 test | Resolved |
| Checkpoint grid | Not stated | Evaluates when `epoch % 1000 == 0 or epoch == 19999`, giving 21 checkpoints {0, 1000, …, 19000, 19999}. Epoch index 0 is the state after the first update | "Peak" = max over these 21 points |
| Train/test alignment | Not stated | Logged train accuracy uses that epoch's pre-update logits; test accuracy is evaluated after the update | One-update misalignment. Aligned curves are measured separately (P5) |
| **Output head of "Bounded Sphere ($\lambda=1.0$)"** | §3.2 and the v2 errata say both sphere variants use the L2-normalized unembedding × $\tau=10$ | `spherical_wd` returns the **raw** `nn.Linear` unembedding; only `spherical_nowd` normalizes and scales by 10 | **Text/code mismatch.** The v2 errata says uniform-attention results did not change (were not rerun), so Table 3 row 2 was almost certainly produced with the raw head. This is the card's "historical head provenance" blocker; P3 resolves it experimentally |
| LayerNorm placement | §3.1 describes a standard residual stream with LayerNorm | `nn.LayerNorm` is applied to the residual stream itself after the embedding, after the attention residual add, and after the MLP residual add (the same positions as $\Pi_S$) | Implementation choice; kept as-is |
| Spherical projection | $\Pi_S$ with $\epsilon=10^{-12}$, Eqs. (3)–(5) | `F.normalize(x, dim=-1)` (eps 1e-12) at the same three positions | Match |
| Uniform attention | Scores → 0, giving weights [1/3, 1/3, 1/3] (Eq. 6) | `scores = zeros(B, H, 3, 3)` then softmax; no mask; readout at position 2 (`=`). Q and K are still computed but get no gradient, so AdamW skips them | Match. Learned positional embeddings are kept (the camera-ready README notes this) |
| Architecture | d=128; 4 heads × 32; MLP 512 with ReLU; 1 layer; vocabulary 114 | Same, with token + learned positional embeddings, bias-free Q/K/V/O and unembedding, and MLP biases | Match (≈227k parameters) |
| Determinism | "executed deterministically" (App. A) | Sets seeds and `cudnn.deterministic=True`; does not call `torch.use_deterministic_algorithms` | GPU runs are not bitwise-repeatable; per-seed outcomes of the oscillating $\lambda=1$ row may vary |
| Environment | Not reported | Camera-ready `requirements.txt` is unpinned and "not a recovered, version-pinned training environment" | We pin our own (documented deviation) |
| Raw histories | — | None published for Table 3; the camera-ready bundle contains no Table 3 logs | Only aggregates and the Figure 2 PNGs can be compared |
| Extra condition | Not in the paper | The notebook also trains a "No Norm Baseline" (WD=1) | Run for completeness; not part of the claim |
| License | Paper is CC BY 4.0 | The README shows an MIT badge, but the repository has **no LICENSE file** (GitHub reports none) | Do not vendor upstream code into the public Space; fetch it at runtime by pinned SHA |

**Related author evidence (different settings; context only, not targets).**

- Source: the camera-ready matched uniform-attention LR sweep, `Camera-ready/notebooks/rebuttal/Uniform_Attention_Matched_LR_Sweep_log5.ipynb`.
- Settings: LayerNorm with raw head, WD=1, $\beta_2=0.999$, seeds 1–3, logged every 5 epochs.
- Only aggregate means are published, in `Camera-ready/analysis/plot_uniform_summary.py`; per-seed histories are not.
- At LR 1e-4, Test-99 is 57,317 epochs with learned attention vs 8,115 with uniform attention. "Test-rise onset − Train-99" is 44,567 vs **+717** epochs.
- So in that setting, uniform attention greatly shortens the post-memorization wait at LR 1e-4 but does not reduce it to ≤ 0. It becomes negative only at LR ≥ 3e-4.

**Hash caveat.**

- `Camera-ready/MANIFEST_SHA256.csv` mixes CRLF- and LF-based hashes. For example, its entry for the original Table 3 notebook matches a CRLF checkout (11,644 bytes), while the raw git blob is 11,384 bytes.
- Provenance is therefore pinned by commit SHA and git blob IDs.
- Upstream must be cloned with `-c core.autocrlf=false`.

## 4. Planned Environment & Execution Platform

- *(Superseded by A1 §10.1: local Docker on an RTX 1000 Ada GPU.)* **Primary platform (proposed): Modal, one NVIDIA L4 per container.** This matches the authors' recorded Colab L4. There is one container per (profile, condition, seed), fanned out with `.map()`. Histories are written to a Modal Volume and synced back to `logs/` and `results/raw/`.
- **Image:**
  - Contents: Debian slim, Python 3.12, a pinned PyTorch CUDA 12.x wheel, and pinned numpy/pandas/matplotlib/scipy.
  - Exact versions are frozen at setup into `env/requirements.txt` and mirrored by `env/Dockerfile`.
  - Each run records its Python/torch/CUDA/cuDNN versions, GPU name and driver in `env/hardware_manifest.json`.
  - The authors' versions are unknown (documented deviation).
- **Determinism (documented deviation; no change to the math):**
  - Set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  - Turn cuDNN deterministic on and benchmark off.
  - Disable TF32 explicitly (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`).
  - If an op has no deterministic kernel, record it and fall back to `warn_only=True`.
  - P7 additionally runs the $\lambda=1$ row with only upstream's original flags.
- **Local:**
  - A CPU-only virtual environment for unit tests, upstream-equivalence tests and the smoke profile.
  - The local RTX 1000 Ada laptop GPU (6 GB) is a fallback.
- **Compute estimate (unverified until the smoke test):**
  - The model has ≈227k parameters. One full-batch step is ≈14 GFLOP (forward and backward on 3,830 three-token sequences), and each run is 20,000 steps.
  - The authors' own recorded Colab timing (camera-ready onset notebook: 8,355 epochs with evaluation every 5 epochs in 70 s) suggests ≈2–3 minutes per 20k-epoch run on a GPU.
  - The core matrix is ≈140 runs (P2 = 40, P3 = 20, P4 = 30, P5 = 30, P7 = 19), or ≈5–7 GPU-hours. That is roughly $5–10 at L4 on-demand rates; check current Modal pricing. P6 adds 90 runs.
  - CPU-only training is estimated at ≈15–30 minutes per run, so CPU is used only for tests and the smoke profile.
  - Storage: dense histories are ≈0.1 MB per run; optional final weights are ≈1 MB per run.
  - No dataset downloads are needed because the data are synthetic. The image build downloads the PyTorch wheel.

## 5. Planned Run Profiles (pre-registered)

**Common settings** unless stated otherwise:

- Data: $p=113$; all 12,769 ordered pairs; 30% train (3,830) / 70% test (8,939); per-seed split as in upstream.
- Model: $d_{\text{model}}=128$; 4 heads × 32; MLP 512 with ReLU; 1 layer.
- Training: full-batch AdamW; LR 1e-4; $\beta=(0.9, 0.98)$; $\epsilon=10^{-8}$ (PyTorch default); no clipping; 20,000 epochs; seeds 1–10.

**Conditions:**

| Condition ID | Normalization | Output head | WD | Role |
|---|---|---|---:|---|
| `ln_wd1` | LayerNorm | raw | 1.0 | Table 3 row 1 (upstream `layernorm`) |
| `sphere_rawhead_wd1` | sphere $\Pi_S$ | raw | 1.0 | Table 3 row 2, code-faithful (upstream `spherical_wd`) |
| `sphere_bounded_wd0` | sphere $\Pi_S$ | bounded, $\tau=10$ | 0.0 | Table 3 row 3 (upstream `spherical_nowd`) |
| `sphere_bounded_wd1` | sphere $\Pi_S$ | bounded, $\tau=10$ | 1.0 | Row 2 as described in the paper text (§3.2, v2 errata) |
| `sphere_rawhead_wd0` | sphere $\Pi_S$ | raw | 0.0 | Completes the head × WD factorial |
| `nonorm_wd1` | none | raw | 1.0 | Upstream extra; not part of the claim |

**Profiles:**

| Profile | Code | Conditions × attention | Seeds | Logging | Purpose |
|---|---|---|---|---|---|
| P0 `test` | ours | — | — | — | Unit and upstream-equivalence tests (CPU) |
| P1 `smoke` | upstream + ours | 3 Table 3 conditions, uniform | 1 | 2,000 epochs, every 100 epochs | Pipeline check only; not evidence |
| **P2 `faithful`** | **upstream, unmodified, run from the pinned blob** | 3 Table 3 conditions (+ `nonorm_wd1`), uniform | 1–10 | Upstream 21-checkpoint grid | **Primary Table 3 reproduction**, plus a Figure 2 analogue (seed 2) |
| P3 `heads` | ours (equivalence-tested) | `sphere_bounded_wd1`, `sphere_rawhead_wd0`, uniform | 1–10 | Dense, aligned | Resolve the head provenance of row 2 |
| P4 `matched` | ours | 3 Table 3 conditions with **learned** attention (scores = $QK^\top/\sqrt{32}$), all else identical | 1–10 | Dense, aligned | Matched control for the "delay bypass" claim |
| P5 `timing` | ours | 3 Table 3 conditions, uniform | 1–10 | Dense, aligned | Aligned train/test onset curves; independent re-run of P2 |
| P6 `extended` (optional) | upstream | 3 Table 3 conditions, uniform | 11–40 | Upstream grid | Tighter success-rate estimates, reported separately |
| P7 `repeat` | upstream | (a) 3 Table 3 conditions, seeds 1–3, determinism on; (b) `sphere_rawhead_wd1`, seeds 1–10, upstream flags only | — | Upstream grid | Check bitwise repeatability and sensitivity to GPU nondeterminism |

- **Dense, aligned logging:** After each logged update, train and test are evaluated in eval mode with the same parameters. We record integer correct counts, accuracy and cross-entropy every 10 epochs, and every epoch for the first 1,000 epochs *(superseded by A1 §10.3: every 5 epochs plus the final epoch)*. Final model weights are saved for the optional open-artifact dataset.
- **P2 harness:**
  - Runs upstream's own `set_seed`, `make_dataset`, `AblatedUnifiedTransformer` and `train_model`.
  - These are executed from the pinned notebook's code cell with `__name__` ≠ `"__main__"`.
  - The harness changes only `SAVE_DIR`, `DEVICE`, the determinism flags (§4) and the condition/seed loop. It writes every returned history to JSON.
- **Optional extension:** run `ln_wd1` with learned attention to 100,000 epochs, to measure its actual grokking time under $\beta_2=0.98$ if it does not reach Test-99 within 20,000 epochs.

## 6. Pre-Registered Metrics

- **Exact held-out accuracy:** `n_correct / 8939` from integer counts. "100%" means `n_correct == 8939`.
- **Per-seed peak (the Table 3 metric):** the maximum test accuracy over the 21-checkpoint upstream grid. Dense-grid peaks are reported separately and never substituted.
- **Row aggregates:** the mean and max of per-seed peaks, and the success count $k$ (seeds whose peak is exactly 100%).
- **Reported separately, never conflated with peak:** final accuracy (epoch 19,999) and accuracy at epochs 5,000, 10,000, 15,000 and 19,999.
- **Timing (dense aligned grid):**
  - Train-99, Test-99, Train-100 and Test-100: the first logged epoch at or above each threshold.
  - Test-rise onset, using the authors' camera-ready definition: the first logged epoch where test accuracy is ≥ 0.10 and gains ≥ 5 points within the next 100 epochs.
  - gap99 = Test-99 − Train-99.
  - Onset − Train-99, and test accuracy at Train-99.
- **Instability (the $\lambda=1$ conditions):** the number of drops of ≥ 1 point after Test-99; the maximum drawdown after Test-99; and the fraction of post-Test-99 checkpoints at 100%.

## 7. Comparison Criteria & Verdict Rules (pre-registered)

The paper states no tolerance. The criteria below are our operationalization, and every per-seed value is reported regardless of the outcome.

**C1 — Table 3 rows (P2, seeds 1–10).** A row is *consistent* if all of the following hold:

- (a) Its success count is not significantly different from the paper's (two-sided Fisher exact test, α = 0.05).
- (b) The paper's mean peak lies inside the 95% percentile-bootstrap CI (10,000 resamples over seeds) of our mean peak.
- (c) For the LayerNorm and $\lambda=0$ rows only: every seed's peak is ≥ 99%, i.e. no seed fails to generalize within 20,000 epochs.

A row is an *exact match* if its success count and its mean peak (to two decimals) both equal the paper's. With n = 10 these tests have low power; for example, 6/10 vs 10/10 gives Fisher p ≈ 0.087. So P6 is reported alongside, and the verdict states this limitation.

**C2 — Independence (P5 vs P2).**

- Our implementation must first pass the CPU equivalence tests on all three Table 3 conditions:
  - initial parameters identical to upstream's;
  - per-step training losses matching upstream to ≤ 1e-6 relative for 200 steps.
- P5 peaks and success counts are then reported next to P2's.
- If the GPU trajectories diverge, report where they diverge. C1 is judged on P2.

**C3 — Head provenance (P3).** Report row 2 under both heads.

- Suppose `sphere_bounded_wd1` reaches 100% on all seeds with stable curves, while `sphere_rawhead_wd1` reproduces the failures. Then the "spherical-with-decay failure" is attributed to the raw output head used in the code. This is reported as a mismatch between the paper text and the code (a documentation error), not as a property of the bounded topology described in §3.2.
- Otherwise, the paper's attribution stands for the architecture it describes.

**C4 — Matched control: "direct generalization / delay removed" (P4 vs P5).** For each Table 3 condition, pair the seeds and compare Test-99, censored at 20,000 epochs if not reached.

- *Supported* if uniform attention reaches Test-99 earlier than the matched learned-attention run in ≥ 9/10 seeds (one-sided sign test, p ≤ 0.011).
- *Contradicted* if learned attention is no later than uniform attention in ≥ 9/10 seeds, meaning there is no delay to bypass under Table 3's settings.

**C5 — "Concurrent rise / no separable memorization phase" (P5).**

- *Supported* if test-rise onset ≤ Train-99 in ≥ 9/10 seeds.
- Otherwise, report "delay reduced, not eliminated" together with the per-seed lag distribution.
- The claim card already anticipates such timing limitations, so this nuance alone does not block `verified`.

**Overall verdict:**

- **`verified`** if all of the following hold:
  - the LayerNorm and $\lambda=0$ rows are consistent (C1);
  - the $\lambda=1$ row is consistent under the code-faithful head (C1);
  - the equivalence tests pass (C2);
  - C4 is supported for the LayerNorm condition (the headline routing ablation).

  The head mismatch (C3) and any timing nuance (C5) are reported as caveats.
- **`falsified`** if any of the following holds, after the equivalence tests and P7 rule out implementation and nondeterminism artifacts:
  - (i) the LayerNorm or $\lambda=0$ row fails C1(c) in ≥ 2 seeds;
  - (ii) C4 is contradicted for the LayerNorm condition;
  - (iii) the $\lambda=1$ row is inconsistent on seeds 1–10, and P6's Clopper–Pearson 95% CI for its success rate excludes 0.6.
- **`inconclusive`** for every other outcome. Examples:
  - P7 shows that GPU nondeterminism flips $\lambda=1$ outcomes.
  - The criteria give a split result.
  - P6 was needed but not run.
  - Compute was blocked.

## 8. Known Risks & Open Questions

- **Unknown original environment:** The authors' exact PyTorch/CUDA versions and Colab image are unknown, and their GPU runs used non-deterministic atomic adds. Per-seed trajectories therefore cannot be matched bitwise; agreement on the aggregates is the realistic target.
- **Low statistical power:** With n = 10, success-rate comparisons are weak (see C1). Extended seeds (P6) add context but do not replace seeds 1–10.
- **Limited published evidence:** No raw Table 3 histories are published, and Figure 2 exists only as PNGs (visual comparison, ±0.03).
- **Learned-attention control:** The LayerNorm control may not reach Test-99 within 20,000 epochs at LR 1e-4. Censoring is handled in C4, and the optional 100k-epoch extension measures its actual grokking time.
- **Licensing:** Upstream code is not redistributed (no LICENSE file); the Space fetches it at runtime by pinned SHA. Our own code is released separately.

## 9. Out of Scope

Tables 1, 2, 4 and 5, Figure 1, the Fourier/FVE analysis (§4.3), the S5/A5 controls and the camera-ready rebuttal sweeps are not part of the official claim. They may be cited as context only.

## 10. Amendment Log

### A1 — Dec 9, 2026, before any experiment was run

No training run, smoke test or benchmark had been executed when A1 was written. A1 changes the execution platform and fixes details that §4–§7 left open; it does not change any criterion's threshold.

1. **Platform.** Local Docker Desktop (WSL2 backend) with the host's NVIDIA RTX 1000 Ada Generation Laptop GPU (6 GB, compute capability 8.9) passed through with `--gpus all`. This is the same Ada architecture as the authors' Colab L4, but a smaller 35 W laptop chip; the difference is recorded as a hardware deviation. Tests, analysis and P8 run in CPU-only containers. Modal is not used.
   - Image `grokking-repro:2603.05228`, built from [`env/Dockerfile`](./env/Dockerfile): `python:3.12-slim` pinned by digest, PyTorch 2.15.0 (PyPI CUDA 13 wheel), and the full transitive `pip freeze` in [`env/requirements.txt`](./env/requirements.txt) (top-level pins in `env/requirements-top.txt`).
   - The Table 3 notebook is added at build time from the pinned commit and verified by its raw-blob SHA-256 (`c02ff799…`). It is never copied into this repository or the Space.
   - Per-run software and hardware details are written into every run record; the image-level manifest is `env/hardware_manifest.json`.
2. **Determinism.** As in §4 (`use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, cuDNN deterministic, benchmark off). TF32 for float32 matmuls is already off by default in PyTorch; it is enforced with `torch.set_float32_matmul_precision("highest")` and the effective state is recorded. cuDNN's TF32 setting only affects convolutions, which this model does not use, so it is left at its default. If an op has no deterministic kernel, the run falls back to `warn_only=True` and records it. P7(b) alone runs with the upstream flags only.
3. **Dense grid.** Every 5 epochs (0, 5, …, 19,995) plus the final epoch (19,999): 4,001 evaluations per 20,000-epoch run, the same `LOG_EVERY = 5` the authors used in their camera-ready timing notebooks. This replaces §5's "every 10 epochs, and every epoch for the first 1,000". The dense grid contains every point of the faithful 21-checkpoint grid. Evaluation only adds forward passes and does not change training; this is checked by requiring P5 to equal P2 bitwise at the shared grid points.
4. **Harness details (P2, P6, P7, P8).**
   - The notebook's single code cell is executed with `__name__ != "__main__"`, so its own experiment loop never runs.
   - While that cell executes, its `os.makedirs` call for the Colab Google Drive `SAVE_DIR` is skipped. Nothing else is intercepted.
   - After execution, only `DEVICE` is set. P1 smoke additionally sets `LOG_EVERY = 100`.
   - The notebook's `tqdm` progress bar is silenced through the `TQDM_DISABLE=1` environment variable, without changing any code.
   - Final weights are saved after `train_model` returns.
5. **P8 `cpu_path` (new; descriptive only).** Upstream code, `sphere_rawhead_wd1`, seeds 1–10, on CPU with a fixed, recorded thread count, faithful grid. It is not used by any criterion.
6. **`ext100k` (descriptive only).**
   - Which runs: every `ln_wd1` learned-attention seed from P4 with no Test-99 within 20,000 epochs.
   - Each is rerun from scratch with our implementation for up to 100,000 epochs on the dense grid.
   - Early stop, checked every 1,000 epochs: stop once test accuracy has been ≥ 99% at every evaluation in the preceding 2,000 epochs.
   - C4 still uses the censored 20,000-epoch values.
   - Consistency check: the first 20,000 epochs must equal the P4 run bitwise.
7. **Parallel workers.**
   - GPU profiles run N training processes concurrently on the one GPU.
   - P1 smoke tries N = 1–4 and picks the highest throughput that leaves ≥ 1 GB of GPU memory free. It also checks that every N gives bitwise-identical outputs.
   - A CPU timing run in P1 sets the P8 worker and thread counts.
8. **Operational definitions** (fixed now, before any run):
   - (a) **C1(b) "inside the CI":** the paper's means are rounded to 0.01 percentage points, so the paper value *p* is inside if `ci_lo − 0.005 ≤ p ≤ ci_hi + 0.005` (all in %). Bootstrap: 10,000 resamples of the 10 per-seed peaks with NumPy `default_rng(20261209)`, percentile interval.
   - (b) **Exact match:** equal success count, and the mean peak in % rounded to 2 decimals equals the paper's.
   - (c) **C3 data and wording.** C3 uses P5 and P3: the same implementation, dense grid, with success judged on the faithful subset of the grid.
     - *Stable curves:* in every seed, Test-99 is reached, final test accuracy (epoch 19,999) is ≥ 99%, and the maximum drawdown after Test-99 is < 5 points.
     - *Reproduces the failures:* `sphere_rawhead_wd1` has fewer than 10/10 successes on seeds 1–10.
   - (d) **C4 censoring.**
     - A Test-99 not reached within the horizon counts as later than any reached value.
     - If both runs of a pair are censored, the pair counts as "learned not later" and not as "uniform earlier".
     - The decision uses the ≥ 9/10 counts. The sign-test p-value is reported over all 10 pairs and with ties removed.
   - (e) **C5 scope.** C5 applies to `ln_wd1` and `sphere_bounded_wd0`, the conditions the paper describes as rising concurrently; `sphere_rawhead_wd1` is reported descriptively. A seed with no detectable onset or no Train-99 counts as not supporting.
   - (f) **P7 rule.**
     - Every P7(a) run must equal its P2 counterpart bitwise; otherwise the verdict cannot be `falsified`.
     - If the λ=1 row's C1 consistency differs between P2 (full determinism) and P7(b) (upstream flags only), the row is declared nondeterminism-sensitive. Then the verdict cannot be `verified`, and falsification route (iii) is unavailable. This implements §7's example "P7 shows that GPU nondeterminism flips λ=1 outcomes" → `inconclusive`.
   - (g) **Route (iii)** uses the Clopper–Pearson 95% CI of the λ=1 success rate on P6 seeds 11–40 only. Seeds 1–40 combined are reported descriptively.
   - (h) **Success** means the test correct count equals 8,939 at some checkpoint of the faithful grid, i.e. a peak of exactly 100%.
9. **Build entries and scope.**
   - Two build entries:
     - an open-artifact dataset: every per-seed curve, final weights, and a per-run table;
     - an explainer Space.
   - The work ends with upload-ready folders. Nothing is uploaded or submitted without explicit approval.

**A1 addendum — P1 smoke calibration (Dec 9, 2026; not evidence; no criterion changed).** Recorded in `results/smoke/calibration.json`.
- One GPU process trains at ≈115 epochs/s. Running 2, 3 or 4 processes at once gives ≈92–96 epochs/s in total, so N = 1 is used: one GPU run at a time, ≈3 min per 20,000-epoch run.
- Every N gave bitwise-identical histories.
- On the GPU, our implementation matched the authors' code exactly at all 21 shared checkpoints, for every smoke run.
- Deterministic mode raised no errors.
- CPU timing: ≈15 epochs/s with 8 threads, about 22 min per 20,000-epoch run. P8 therefore uses 1 worker × 8 threads and runs alongside the GPU queue.
- Estimated GPU time: ≈12–14 h for P2–P7 plus `ext100k`; P8 adds ≈4 h on the CPU in parallel.
- The first smoke attempt failed because the launcher started the container without `--gpus all` (the profile lacked a `device` key). Its logs and failed records are kept.
