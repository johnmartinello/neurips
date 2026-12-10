---
title: Geometric Grokking (2603.05228) Reproduction
emoji: 🌀
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Table 3 uniform-attention ablation repro (arXiv:2603.05228)
tags:
  - neurips-2026
  - reproducibility
  - grokking
  - mechanistic-interpretability
  - arxiv:2603.05228
---

# Reproduction: *The Geometric Inductive Bias of Grokking* (`arXiv:2603.05228`), Table 3

**Event:** [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro)  
**Verdict:** `verified` (all pre-registered criteria C1, C2, C4 and P7 passed across 249 complete runs; see [Deviations from the paper and limitations](#deviations-from-the-paper-and-limitations) for important caveats on the λ=1 extended-seed success rate, output-head instability, and LayerNorm's residual timing gap)  
**Execution platform:** local Docker (Docker Desktop on WSL2) with one NVIDIA RTX 1000 Ada Generation Laptop GPU (6 GB, compute capability 8.9). The paper used a Colab L4. Modal was not used.

### Published Hugging Face artifacts

- **Reproduction Space (this page):** [johnlmao/neurips26-repro-2603-05228](https://huggingface.co/spaces/johnlmao/neurips26-repro-2603-05228)
- **Explainer Space (build entry):** [johnlmao/neurips26-explainer-2603-05228](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2603-05228)
- **Open artifact (build entry), every training curve and final weight:** [johnlmao/neurips26-grokking-curves-2603-05228](https://huggingface.co/datasets/johnlmao/neurips26-grokking-curves-2603-05228)
- **Agent trace (`format:agent-traces`):** [johnlmao/neurips26-trace-2603-05228](https://huggingface.co/datasets/johnlmao/neurips26-trace-2603-05228)

## Main takeaway

The main pattern from the original paper holds up when we run their setup faithfully: projecting activations onto a sphere without weight decay (λ=0) reliably triggers fast, rock-solid generalization across all 40 runs, easily outperforming standard LayerNorm. Adding finer-grained controls, however, revealed two things that the paper's coarse logging missed. First, while fixed uniform attention does speed up LayerNorm quite a bit compared to standard learned attention, LayerNorm still has a noticeable lag between memorizing the data and actually generalizing—whereas the λ=0 spherical model generalizes right as it memorizes, even with standard learned attention. Second, only looking at peak scores hides massive mid-training accuracy crashes in both LayerNorm and the λ=1 spherical setup; even when using the paper's normalized output head to fix the peak count for λ=1, it still suffers severe drops mid-run, leaving the normalized head with zero weight decay as the only setup that stays completely stable.

The one honest caveat is that when we expanded the unnormalized λ=1 setup to 30 extra runs, it hit 100% accuracy far less often than the paper's original 10-run sample suggested (23% of runs versus 60%), even though its average peak score ended up in the same ballpark.

## The claim

- **Claim card:** [`2603.05228.json`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2603.05228.json)
- **Paper:** [arXiv:2603.05228v3](https://arxiv.org/abs/2603.05228v3), Alper Yıldırım (NeurIPS 2026).
- **Target:** Table 3 (p. 11) and Figure 2 (p. 12), the *Uniform Attention Ablation*. A one-layer transformer learns `(a + b) mod 113` from 30% of all pairs. Replacing learned attention with uniform attention (every token gets weight 1/3) is reported to let models reach 100% test accuracy and "completely bypass the grokking delay". The numbers are peak test accuracy over 20,000 epochs and the number of seeds out of 10 that reach 100%:

| Row (paper label) | Mean peak | Max peak | Seeds at 100% |
|---|---:|---:|---:|
| LayerNorm Baseline (WD=1.0) | 100.00% | 100.00% | 10/10 |
| Bounded Sphere (λ=1.0) | 97.65% | 100.00% | 6/10 |
| Bounded Sphere (λ=0.0) | 100.00% | 100.00% | 10/10 |

- **Official code (pinned):** [`AlperYildirim1/geometric-grokking`](https://github.com/AlperYildirim1/geometric-grokking/tree/a73f13ec9c5b5af6b8abee796956b0a52927e76a) @ `a73f13e`. Table 3 was produced by `Final_No_attention_all_models.ipynb`. The repository has no license file, so its code is **not** included here. The Docker build downloads the notebook from the pinned commit and checks its SHA-256.
- **Protocol:** [PROTOCOL.md](./PROTOCOL.md) was pre-registered before any experiment ran. It covers the targets, a provenance audit of paper vs. code, the metrics, the comparison criteria C1–C5 and the verdict rules. Amendment A1 (§10) was also written before any run.

## Results

### Verdict: `verified`

Computed mechanically by [`scripts/analyze.py`](./scripts/analyze.py) from all 249 complete run records under the pre-registered rules in [PROTOCOL.md](./PROTOCOL.md) §7 and Amendment A1 (§10):

- All three Table 3 rows pass **C1** consistency on seeds 1–10 using the authors' unmodified notebook code (P2).
- **C2** CPU equivalence passed with `0.0` relative loss difference and bitwise-identical final weights across all 6 conditions.
- **C4** matched learned-attention control is supported for LayerNorm (`10/10` seeds reach Test-99 earlier with uniform attention; sign-test $p = 0.00098$).
- **P7** rules out repeatability and nondeterminism artifacts (`9/9` P7a repeats match P2 bitwise in both histories and final weight tensors; `10/10` P7b runs with upstream flags only match P2 identically with 0 success flips).

### Table 3 comparison (P2: authors' notebook, seeds 1–10, 20,000 epochs, 21-checkpoint grid)

| Table 3 row (paper label) | Paper mean peak | Ours mean peak (95% boot CI) | Ours mean final | Paper 100% | Ours 100% | Fisher *p* | C1 consistent | Exact match | Seeds 11–40 (P6) |
|---|---:|---|---:|---:|---:|---:|---|---|---:|
| LayerNorm Baseline (WD=1.0) | 100.00% | **100.00%** (`99.9989%`, `[100.00, 100.00]`) | 99.64% | 10/10 | **9/10** | 1.000 | Yes | No | 28/30 (93.3%) |
| Bounded Sphere (λ=1.0, raw head) | 97.65% | **98.73%** (`[97.33, 99.76]`) | 98.50% | 6/10 | **3/10** | 0.370 | Yes | No | 7/30 (23.3%) |
| Bounded Sphere (λ=0.0) | 100.00% | **100.00%** (`[100.00, 100.00]`) | 100.00% | 10/10 | **10/10** | 1.000 | Yes | Yes | 30/30 (100.0%) |
| *Extra: No Norm (WD=1.0, not in claim)* | *—* | *32.00% (max 40.53%)* | *31.99%* | *—* | *0/10* | *—* | *—* | *—* | *—* |

- In LayerNorm (P2), the single non-100% seed is seed 4, which peaks at **99.9888%** (`8,938 / 8,939` test pairs correct); seed 8 reaches 100% peak but finishes at `96.45%` due to a late slingshot drop. Full per-seed peaks, fixed-epoch snapshots (5k, 10k, 15k, 19,999), and dense peaks are in [`results/table3_per_seed.csv`](./results/table3_per_seed.csv) and [`results/per_run_metrics.csv`](./results/per_run_metrics.csv).

![Table 3 per-seed peaks](results/figures/table3_peaks.png)

### Figure 2 comparison (seed 2, qualitative)

Per-seed trajectories are not expected to match bitwise across different GPUs/library stacks (PROTOCOL.md §2, §8). Below is our qualitative check comparing visual reads of the published Figure 2 PNGs (±0.03) with our P2 seed-2 runs on the same 1,000-epoch grid, alongside the 5-epoch aligned curves from P5:

| Condition | Feature | Paper Fig. 2 (visual read) | Ours (P2, seed 2) |
|---|---|---:|---:|
| `ln_wd1` | `train_ge_0.99_epoch` | 2000 | 3000 |
| `ln_wd1` | `test_at_1000` / `test_at_2000` / `test_at_5000` | 0.06 / 0.31 / 0.82 | 0.056 / 0.295 / 0.9406 |
| `ln_wd1` | `test_ge_0.99_epoch` / `test_1.0_epoch` | 8000 / 9000 | 6000 / 9000 |
| `sphere_rawhead_wd1` | `train_at_5000` / `test_at_5000` / `test_at_10000` | 0.83 / 0.44 / 0.925 | 0.7687 / 0.3485 / 0.7056 |
| `sphere_rawhead_wd1` | `test_first_ge_0.99_epoch` / `test_1.0_epochs` | 13000 / `[17000, 19000]` | 14000 / `[19000, 19999]` |
| `sphere_rawhead_wd1` | `test_final` / `oscillates_after_15000` | 0.955 / `true` | 1.0 / `false` |
| `sphere_bounded_wd0` | `train_at_2000` / `test_at_2000` / `test_1.0_epoch` | 0.99 / 0.73 / 3000 | 0.9945 / 0.7287 / 5000 |

![Figure 2 comparison](results/figures/figure2_comparison.png)

### Secondary pre-registered criteria (C2–C5) and diagnostics

- **C2 (Implementation equivalence on CPU, 200 steps, 6 conditions):** **passed** (`max_rel_loss_diff = 0.0`, identical initial weights, bitwise-identical final weights; [`results/equivalence_report.json`](./results/equivalence_report.json)). On GPU, P5 (our code) matches P2 (authors' notebook) bitwise at all 21 shared checkpoints on **30/30** runs.
- **C3 (2×2 output head × weight decay factorial on the uniform sphere, P5 + P3 dense grid) → `paper_attribution_stands` (with a key nuance):**

| Cell | Seeds at 100% (paper grid) | Mean grid peak | Mean final | Seeds reaching Test-99 | Max drawdown after Test-99 |
|---|---:|---:|---:|---:|---:|
| `sphere_rawhead_wd1` (authors' code, λ=1) | 3/10 | 98.73% | 98.50% | 8/10 | 15.54% |
| `sphere_bounded_wd1` (paper text, λ=1) | **10/10** | **100.00%** | 99.82% | 10/10 | **74.67%** (55.1%–74.7% across all 10 seeds) |
| `sphere_rawhead_wd0` (raw head, λ=0) | 2/10 | 85.60% | 85.59% | 4/10 | 0.49% |
| `sphere_bounded_wd0` (paper & code, λ=0) | **10/10** | **100.00%** | **100.00%** | 10/10 | **0.13%** (0 drops ≥ 1 pt) |

  Switching λ=1 to the paper text's normalized head (`sphere_bounded_wd1`) raises 100%-peak success from 3/10 to 10/10, **but every single seed then suffers 63–136 transient drops ≥ 1 pt and drawdowns of 55.1%–74.7%** (failing the pre-registered stability check `< 5%`). Meanwhile, removing weight decay *without* the bounded head (`sphere_rawhead_wd0`) drops success to 2/10. Both the bounded head and λ=0 are needed for stable 100% generalization.

![Heads factorial](results/figures/heads_factorial.png)

- **C4 (Matched control: uniform vs. learned attention on Test-99 at 20k horizon, P4 vs. P5):**
  - **LayerNorm (`ln_wd1`):** uniform earlier in **10/10** seeds (sign-test $p = 0.00098$; all 10 learned seeds censored at 20k vs. uniform Test-99 at epochs 5,990–15,630, median 10,032) → **supported**.
  - **Sphere λ=1 (`sphere_rawhead_wd1`):** uniform earlier in **6/10** seeds ($p = 0.377$; 3 learned and 2 uniform censored; 1 tie).
  - **Sphere λ=0 (`sphere_bounded_wd0`):** uniform earlier in **6/10** seeds ($p = 0.377$; 0 censored; learned Test-99 = 1,895–2,885 vs. uniform 2,070–3,990). Learned attention already generalizes quickly without uniform attention.

![Uniform vs learned](results/figures/uniform_vs_learned.png)

- **C5 (Concurrent rise: `test_rise_onset <= Train-99` on dense aligned grid, P5):**
  - **LayerNorm (`ln_wd1`):** **0/10** (`Train-99` = 2,025–2,710, median 2,168; `onset` = 2,735–5,510, median 4,190; `onset - Train-99` = **+700 to +2,985** epochs, median +1,725; test accuracy at Train-99 is only 27.4%–30.6%).
  - **Sphere λ=0 (`sphere_bounded_wd0`):** **10/10** (`onset - Train-99` = −845 to −430 epochs, median −590; test accuracy at Train-99 is 59.1%–81.2%).
  - **Sphere λ=1 (`sphere_rawhead_wd1`):** **10/10** (`onset - Train-99` = −6,875 to −3,615 epochs, median −5,215; test accuracy at Train-99 is 83.0%–97.2%).

![Onset vs Train-99](results/figures/onset_vs_train99.png)

### Extended and sensitivity runs (P6, P7, P8, `ext100k`)

- **P6 extended seeds (11–40, authors' notebook):**

| Row | Seeds 1–10 (95% CP CI) | Seeds 11–40 (95% CP CI) | Seeds 1–40 (95% CP CI) | Mean peak (11–40) |
|---|---|---|---|---:|
| `ln_wd1` | 9/10 `[0.55, 1.00]` | 28/30 `[0.78, 0.99]` | 37/40 `[0.80, 0.98]` | 99.99% |
| `sphere_rawhead_wd1` | 3/10 `[0.07, 0.65]` | **7/30 `[0.10, 0.42]`** | 10/40 `[0.13, 0.41]` | 97.41% |
| `sphere_bounded_wd0` | 10/10 `[0.69, 1.00]` | 30/30 `[0.88, 1.00]` | 40/40 `[0.91, 1.00]` | 100.00% |

![Extended success rates](results/figures/extended_success.png)

- **P7 repeatability & determinism (authors' notebook):**
  - P7(a) matches P2 bitwise on **9/9** runs (both training histories and every final weight tensor are bitwise identical; raw `.safetensors` file SHA-256 differs on 7/9 pairs solely because `safetensors` writes `__metadata__` header keys in randomized order).
  - P7(b) (upstream flags only on λ=1, seeds 1–10) produces **10/10** identical histories to P2 with `0` success flips (`mean peak 98.73%`, `3/10`).
- **P8 CPU numerical path (λ=1, seeds 1–10, 8 CPU threads):** `0/10` identical trajectories vs. GPU (expected floating-point divergence), `9/10` success-flag agreement — **4/10** reach 100% (seed 9 flips to 100% on CPU; Fisher $p = 0.656$ vs. paper's 6/10) with mean peak **98.70%** ([`results/cpu_path.csv`](./results/cpu_path.csv)).
- **`ext100k` (all 10 censored P4 LayerNorm learned-attention seeds, up to 100,000 epochs):** first 20k epochs match P4 bitwise on **10/10** seeds. **9/10** seeds eventually grok to Test-99 at epochs **36,690–95,170** (median 61,165) and 100% at epochs 37,665–96,175; seed 10 reaches only **45.33%** peak (`45.21%` final) by epoch 99,999 ([`results/ln_learned_100k.csv`](./results/ln_learned_100k.csv)).

![LayerNorm learned 100k](results/figures/ln_learned_100k.png)

Full numerical tables and all 9 figures are in [`results/summary_report.md`](./results/summary_report.md), [`results/verdict_summary.json`](./results/verdict_summary.json), [`results/consistency_checks.json`](./results/consistency_checks.json), and [`results.json`](./results.json). A narrative synthesis of the paper's problem, our mechanistic findings, and both paper and reproduction limitations is in [`docs/findings.md`](./docs/findings.md).

## What was run

Every run trains from scratch for 20,000 full-batch epochs, except `ext100k`, which goes up to 100,000. All runs use LR 1e-4 and AdamW with β=(0.9, 0.98) and seeds as listed. Each seed has its own train/test split. All GPU runs except P7b use deterministic algorithms.

| Profile | Code | What | Runs |
|---|---|---|---:|
| P0 `test` | ours + authors' | 56 unit tests. Our reimplementation equals the authors' code on CPU: identical initial parameters, identical losses for 200 steps, and bitwise-identical final weights, for all 6 conditions | – |
| P1 `smoke` | both | 2,000-epoch runs on the GPU. They calibrate parallelism, confirm identical outputs for 1–4 parallel workers, and show our code matches the authors' at all 21 shared checkpoints (not evidence) | 48 |
| **P2 `faithful`** | **authors' notebook** | **Table 3 itself:** 4 notebook models × seeds 1–10 × uniform attention, on the paper's 1,000-epoch grid | 40 |
| P5 `timing` | ours | The 3 Table 3 rows × seeds 1–10, evaluated every 5 epochs with train and test aligned after the same update | 30 |
| P3 `heads` | ours | The two missing sphere variants (λ=1 with the bounded head the paper describes, λ=0 with the raw head), seeds 1–10 | 20 |
| P4 `matched` | ours | Matched control: the 3 rows with **learned** attention and otherwise identical settings, seeds 1–10 | 30 |
| P7 `repeat` | authors' notebook | (a) repeat of P2 for 3 rows × seeds 1–3; (b) the λ=1 row with only the authors' own determinism flags, seeds 1–10 | 19 |
| P6 `extended` | authors' notebook | The 3 rows × seeds 11–40, to put n = 10 in context | 90 |
| `ext100k` | ours | LayerNorm with learned attention, for each P4 seed that had not reached 99% test accuracy by epoch 20,000, continued up to 100,000 epochs (descriptive only) | 10 |
| P8 `cpu_path` | authors' notebook | The λ=1 row on CPU (8 threads), seeds 1–10 (descriptive only) | 10 |

The definitions are pre-registered in PROTOCOL.md §6 and A1.8:

- **Peak:** the maximum test accuracy over the paper's 21 checkpoints (every 1,000 epochs plus epoch 19,999).
- **Success:** exactly 8,939/8,939 test pairs correct at one of those checkpoints.
- **Train-99 / Test-99:** the first logged epoch with accuracy ≥ 99%.
- **Test-rise onset:** the authors' camera-ready rule: the first epoch where test accuracy is ≥ 10% and gains ≥ 5 points within the next 100 epochs.

## Deviations from the paper and limitations

- **Hardware and software.**
  - We used an RTX 1000 Ada laptop GPU, PyTorch 2.15.0 (CUDA 13.2, cuDNN 9.26) and Python 3.12 in a pinned image. The authors used a Colab L4 with unrecorded library versions.
  - The two GPUs share the Ada architecture, but per-seed trajectories are not expected to match the paper bitwise. Floating-point differences grow over 20,000 epochs, so agreement is judged on the per-row aggregates.
- **Determinism.** We enabled PyTorch's deterministic algorithms; the authors did not. P7b reruns the most sensitive row (λ=1) with only the authors' flags to check whether this matters.
- **The λ=1 output head.**
  - The paper says both sphere rows use a normalised output head (logits = 10·cos).
  - In the code that produced Table 3, the λ=1 row uses the plain linear head.
  - P2 follows the code. P3 runs the variant the paper describes, so both readings are reported (criterion C3).
- **Harness.** The authors' notebook runs unmodified inside our harness, with three exceptions:
  - one `os.makedirs` call for the Colab Google Drive folder is skipped;
  - `DEVICE` is set after the cell runs;
  - the progress bar is silenced with `TQDM_DISABLE=1`.

  The harness then runs the notebook's own seed, dataset, model and training functions for each condition and seed (A1.4).
- **Statistical power.** With 10 seeds, success counts are only weakly testable; for example, 6/10 vs. 10/10 gives Fisher p ≈ 0.087. Seeds 11–40 (P6) are reported alongside but do not replace seeds 1–10.
- **Figure 2** is only available as images, so it is compared visually.
- **Extended-seed success rate for λ=1 (P6).** On seeds 1–10 (P2), `sphere_rawhead_wd1` passes C1 (3/10 vs. 6/10, Fisher $p = 0.370$; mean peak 98.73%, 95% CI `[97.33%, 99.76%]` contains 97.65%). On the 30-seed extension (P6, seeds 11–40), however, only **7/30 (23.3%)** hit 100% (Clopper–Pearson 95% CI `[9.9%, 42.3%]`, excluding the paper's 60%), even though the 30-seed mean peak (97.41%) matches the paper closely (97.65%). Under our pre-registered rules, falsification route (iii) requires inconsistency on seeds 1–10 *and* P6 CI exclusion, so the verdict remains `verified`, but the exact-100% hit rate on our hardware/software stack is substantially lower than 60%.
- **LayerNorm's residual timing gap (C5) and hidden slingshot drops.** Uniform attention cuts LayerNorm's grokking time by ~4×–10× relative to learned attention (Test-99 median 10,032 vs. 61,165+ epochs; C4 = 10/10), yet does **not** completely bypass the delay: in 10/10 seeds, test accuracy at Train-99 is 27.4%–30.6% and test-rise onset lags Train-99 by +700 to +2,985 epochs (C5 = 0/10). Furthermore, the 5-epoch grid exposes post-Test-99 transient collapses in LayerNorm (6–33 drops ≥ 1 pt per seed, max drawdown 35.1%–83.2%) that the paper's 1,000-epoch grid mostly misses.
- **Sphere λ=0 generalizes quickly even with learned attention.** In the matched control (P4), learned-attention `sphere_bounded_wd0` reaches Test-99 in 1,895–2,885 epochs with 0 drops ≥ 1 pt, matching uniform attention (2,070–3,990 epochs; C4 = 6/10, $p = 0.377$). For the bounded sphere without weight decay, the spherical topology and bounded head — not removing attention routing — already eliminate the grokking delay.
- **Peak vs. final accuracy.** Table 3's 21-checkpoint peak hides late-epoch drops (LayerNorm seed 8 peaks at 100% but ends at 96.45%; `sphere_bounded_wd1` hits 100% peak on 10/10 seeds despite 55%–75% mid-training drawdowns). Peak, final, and fixed-epoch accuracies are kept separate in every output CSV.

## Execution notes

- **Dec 9, 2026, 20:10 UTC.** The GPU queue (P2 → P5 → P3 → P4 → P7 → P6 → ext100k) and the CPU queue (P8) were started from the host with `scripts/run_all.py`, one Docker container per step.
- **Dec 9, 21:10 UTC.** Both queues were moved into two long-running detached containers, `gg-queue-gpu` and `gg-queue-cpu`, running `run_all.py --in-container`. This makes them independent of the IDE session. The switch happened right after P2's 20th run finished:
  - the host orchestrators were stopped first, then their step containers;
  - the P2 run that had started 25 seconds earlier was interrupted and later rerun from scratch;
  - the P8 run in progress (seed 3, started 8 minutes earlier) was also rerun from scratch;
  - the interrupted runs' partial logs are kept under `logs/runs/`. The two host step logs `logs/20261209T201038Z_faithful.log` and `logs/20261209T201038Z_cpu_path.log` end without an exit footer. Completed runs were not affected; the scheduler skips them by spec hash.
- **Dec 10, 2026, 00:33–09:38 UTC.** Both detached queues finished with exit code `0` and **zero failed runs** across all 249 runs (P8 CPU finished at 00:33 UTC; the GPU queue finished `ext100k` at 09:38 UTC). Total wall clock across the overnight run was ~13.5 hours (P8 ran concurrently on CPU).
- **Dec 10, 2026, 13:51–14:05 UTC.** Analysis ran on all 249 runs (`logs/20261210T135156Z_analyze.log`). Inspection revealed that `P7a_vs_P2` flagged 7/9 final-weight SHA-256 mismatches solely because `safetensors` serializes `__metadata__` header keys in randomized order (all 9/9 weight tensors were bitwise identical, `max_diff = 0.0`). `scripts/analyze.py` was updated to compare `.safetensors` tensors bitwise, `scripts/plots.py` moved the `ln_learned_100k.png` horizon label out of the curves, and `analyze` was rerun (`logs/20261210T135425Z_analyze.log`). All 9/9 P7(a) repeats then passed bitwise equality. Packaging (`logs/20261210T140042Z_package.log`) and the full P0 test suite (`logs/20261210T140229Z_test.log`: 55 passed, 6/6 CPU equivalence passed) completed with exit code `0`. A 56th unit test was added when extending `scripts/scrub_trace.py` to support VS Code Chat JSON exports (56 passed).

## Reproduce

Requirements: Docker with NVIDIA GPU support (`docker run --gpus all` must work) and Python 3 on the host to launch the steps. The whole pipeline runs in the pinned image.

```bash
docker build -f env/Dockerfile -t grokking-repro:2603.05228 .
python scripts/run_all.py --profile full          # test → smoke → P2–P8 → analyze → package
python scripts/run_all.py --steps faithful        # or individual steps; finished runs are skipped
```

- The steps of `full` are `test, smoke, faithful, timing, heads, matched, repeat, extended, ext100k, cpu_path, analyze, package`. The `core` sequence is a shorter variant: `test, smoke, faithful, timing, heads, matched, repeat, analyze`.
- Every step writes `logs/<UTC>_<step>.log` and appends one line to `logs/runs_manifest.jsonl`. Every run writes `results/raw/<profile>/<run_id>.json` and `logs/runs/<profile>/<run_id>.log`.
- Failed attempts are kept under `results/raw/<profile>/failed/`.
- A run is skipped only if a complete record with the same spec hash already exists.
- Measured cost on this machine:
  - ≈160 s per 20,000-epoch GPU run with the authors' code, ≈190 s with ours on the dense grid;
  - ≈25.4 min per CPU run (P8, 8 threads);
  - **Total training time (sum of per-run training loops):** 1,039.7 min (17.33 h) — **786.0 min (13.10 h) on GPU** across 239 runs (P2 107.8, P5 98.7, P3 65.5, P4 119.4, P7a 21.2, P7b 23.4, P6 206.4, `ext100k` 143.6 min) plus **253.7 min (4.23 h) on CPU** across 10 P8 runs. Wall time was ~13.5 h because CPU P8 ran concurrently with the GPU queue.
- `scripts/fetch_paper_figures.py` downloads the paper's Figure 2 panels (CC BY 4.0) from the arXiv source and checks the archive's SHA-256 against PROTOCOL.md. Behind a TLS-inspecting proxy the container may reject the certificate; run the script on the host instead. It needs only the Python standard library.

## Layout

```text
README.md            this page (Space card)        PROTOCOL.md      pre-registered protocol + Amendment A1
results.json         reported vs. measured          index.html       static Space landing page
configs/experiments.json   conditions, targets, profiles, criteria (read by every script)
env/                 Dockerfile, requirements.txt (49 pins), requirements-top.txt, hardware_manifest.json
scripts/             run_all.py (host entry point), run_profile.py (in-container scheduler), grokking.py (our
                     implementation), upstream_harness.py (runs the authors' notebook), train_one.py, metrics.py,
                     verdict.py, analyze.py, plots.py, check_equivalence.py, capture_env.py, fetch_paper_figures.py,
                     export_artifact.py, build_space.py, precheck_space.py, scrub_pii.py, scrub_trace.py
tests/               unit and equivalence tests (P0)
results/             raw/<profile>/ run records (incl. failed/), figures/, CSV tables, summary_report.md,
                     verdict_summary.json, consistency_checks.json, equivalence_report.json, smoke/calibration.json
logs/                one log per step, runs/<profile>/ one log per run, runs_manifest.jsonl
docs/pre_run_map.md  the research map written before any run (historical)
docs/findings.md     narrative analysis of the problem, results, nuances, and limitations
```

Final weights (`artifacts/`), the explainer (`explainer/`), the open-artifact folder (`open_artifact/`) and the agent trace (`traces/`) are published separately; see the links above.

## Agent and human contributions

- **Agent:** the work was done across two VS Code Copilot agent sessions (Copilot SDK):
  - **Primary session (Claude Opus 5.5):** read the paper and the authors' code, wrote the pre-registered protocol and Amendment A1, built the Docker environment, harness, reimplementation, unit tests, analysis/packaging scripts, explainer, and dataset cards, and executed all 249 training runs.
  - **Verification & finalization session (Gemini 4 Neon):** audited all 249 completed run records and weight checksums, ran `analyze`, fixed the `.safetensors` header-order comparison in `scripts/analyze.py`, the label placement in `scripts/plots.py`, and the C3 copy in `explainer/app.mjs`, verified and screenshotted the live explainer, finalized this README, packaged the Space and open artifact, and reran the P0 test suite.

  Both session logs are preserved for the trace dataset.
- **Human:** the author chose the paper, made the planning decisions (which optional runs and build entries to include, and whether to publish), reviewed the outputs, and wrote the main takeaway and the explainer's "Why I chose this concept" section.
- **Other reproductions consulted:** none.

## License and attribution

Our code and documentation are released under the MIT license. The authors' code is not included; it is referenced by pinned commit. The three paper panels in `results/figures/paper/` are from arXiv:2603.05228v3 (CC BY 4.0, © Alper Yıldırım) and are reproduced unchanged; see `results/figures/paper/ATTRIBUTION.md`.
