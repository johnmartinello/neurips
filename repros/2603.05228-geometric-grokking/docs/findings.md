# Findings & Analysis — *The Geometric Inductive Bias of Grokking* (`arXiv:2603.05228v3`)

This note summarizes the scientific question behind Table 3 and Figure 2 of `arXiv:2603.05228v3`, interprets what our 249-run reproduction actually observed, and separates the limitations of the paper's claim from the limitations of our reproduction. For exact numbers and pre-registered criteria, see [README.md](../README.md), [PROTOCOL.md](../PROTOCOL.md), and [results/summary_report.md](../results/summary_report.md).

---

## 1. What the paper analyzes and why it is interesting

**The phenomenon (grokking).**  
When a small transformer is trained on modular addition—given `[a, b, =]`, predict `(a + b) mod 113` from 30% of all ordered pairs—standard LayerNorm models quickly memorize the training split (~1,000–2,000 epochs) while test accuracy stays near chance for tens of thousands of epochs before suddenly jumping to 100%.

**The paper's hypothesis.**  
Grokking is usually explained as an optimization effect of weight decay slowly pruning a high-norm memorizing solution until a simpler generalizing circuit wins. Yıldırım argues that the delay is largely driven by **architectural geometry and data-dependent attention routing**:

1. **Spherical topology + bounded logits ($\lambda = 0$):** Projecting activations onto the unit hypersphere ($\Pi_S(x) = x / \|x\|$) and computing logits as $10 \cdot \cos(\cdot)$ prevents unbounded radial norm growth, enabling fast generalization with zero weight decay.
2. **Uniform Attention Ablation (Table 3 / Figure 2, our claim target):** Freezing attention weights to `[1/3, 1/3, 1/3]` (scores fixed at 0) is reported to let even standard **LayerNorm (WD=1.0)** reach 100% test accuracy quickly and *"entirely bypass the prolonged grokking plateau,"* while combining spherical projection with weight decay ($\lambda = 1.0$) destabilizes training and causes some seeds to fail (`6/10` reaching 100%, mean peak `97.65%`).

**Why this claim warranted deeper controls.**  
Beyond testing whether attention routing acts as a memorization trap, the official claim card flagged two unresolved issues: (1) a paper-vs-code mismatch on the $\lambda=1$ output head (the paper text describes a normalized `10·cos` head, while the Table 3 notebook uses a plain linear head), and (2) the lack of a matched learned-attention control (Table 1 used $\beta_2 = 0.999$, whereas Table 3 used $\beta_2 = 0.98$) and dense aligned train/test curves to evaluate the *"no delay"* interpretation.

---

## 2. Synthesis of our findings (Verdict: `verified`, with four nuances)

All 249 runs completed in a pinned Docker image (`grokking-repro:2603.05228`, PyTorch 2.15.0, CUDA 13.2) with zero failures outside smoke calibration, bitwise-identical CPU equivalence (`max_rel_loss_diff = 0.0` across all 6 conditions), `30/30` bitwise P5-vs-P2 agreement on the shared 21-checkpoint grid, `9/9` bitwise P7(a) determinism repeatability, and `10/10` P7(b) agreement with upstream flags only.

### A. Table 3 reproduces on seeds 1–10 (P2), while $n=40$ (P6) lowers the $\lambda=1$ hit rate
- **LayerNorm (WD=1.0):** Paper `100.00%` (`10/10`) vs. Ours `100.00%` (`99.9989%`, `9/10`, Fisher $p = 1.000$; seed 4 peaks at `8,938/8,939` = `99.9888%`). Seeds 11–40 reach `28/30` (`93.3%`, mean peak `99.99%`).
- **Bounded Sphere ($\lambda=1.0$, raw head):** Paper `97.65%` (`6/10`) vs. Ours `98.73%` (`3/10`, Fisher $p = 0.370$, 95% bootstrap CI `[97.33%, 99.76%]` includes `97.65%`). Seeds 11–40 reach only **7/30 (23.3%, 95% Clopper–Pearson CI `[9.9%, 42.3%]`)** at exactly 100%, although the 30-seed mean peak (`97.41%`) closely matches the paper (`97.65%`).
- **Bounded Sphere ($\lambda=0.0$, bounded head):** Paper `100.00%` (`10/10`) vs. Ours `100.00%` (`10/10`, exact match) and **30/30** on seeds 11–40 (**40/40** overall).
- **No Norm baseline (`nonorm_wd1`, upstream extra):** Fails completely (`32.00%` mean peak, max `40.53%`, `0/10`), confirming normalization/geometry is necessary even with uniform attention.

### B. Uniform attention greatly shortens LayerNorm's delay, but does not remove it (C4, C5, `ext100k`)
- **Matched learned-attention control (C4 = `10/10`, sign-test $p = 0.00098$):** With learned attention under identical settings (P4), `0/10` LayerNorm seeds reach 99% test accuracy within 20,000 epochs. Extending those 10 seeds to 100,000 epochs (`ext100k`, [results/ln_learned_100k.csv](../results/ln_learned_100k.csv)) shows 9/10 eventually grok at epochs **36,690–95,170** (median `61,165`) and seed 10 remains at `45.33%` peak at epoch 100k. Uniform attention reaches Test-99 in **5,990–15,630 epochs** (median `10,032`)—roughly a **4×–10× speedup**.
- **Residual timing lag (C5 = `0/10`):** On the 5-epoch aligned grid ([results/timing_summary.csv](../results/timing_summary.csv)), `0/10` LayerNorm seeds show a concurrent rise. At `Train-99` (epochs `2,025–2,710`), test accuracy is only **27.4%–30.6%**, and test-rise onset lags `Train-99` by **+700 to +2,985 epochs** (median `+1,725`). Uniform attention compresses LayerNorm's grokking delay rather than completely bypassing it.

### C. For Sphere ($\lambda=0$), attention routing was never the bottleneck (C4)
- In the matched control ([results/matched_control.csv](../results/matched_control.csv)), learned-attention `sphere_bounded_wd0` reaches Test-99 in **1,895–2,885 epochs** with zero post-convergence drops, matching uniform attention (**2,070–3,990 epochs**; C4 = `6/10`, $p = 0.377$).
- Both learned and uniform `sphere_bounded_wd0` exhibit genuinely concurrent rises (`onset` occurs **430–845 epochs before** `Train-99`, C5 = `10/10`). Here, the spherical geometry and bounded head alone eliminate the grokking delay.

### D. The $\lambda=1$ output-head factorial shows *both* the bounded head and $\lambda=0$ are required (C3)
Testing all four cells of `{raw head, bounded 10·cos head} × {λ=1, λ=0}` ([results/heads_factorial.csv](../results/heads_factorial.csv), [results/instability.csv](../results/instability.csv)):
- `sphere_rawhead_wd1` *(authors' code)*: `3/10` at 100%, mean peak `98.73%`, slow and noisy (max drawdown `15.5%`).
- `sphere_bounded_wd1` *(paper text)*: **10/10** hit 100% peak early (`Test-99` at `2,030–3,920` epochs), **but every seed then suffers violent transient collapses** (`63–136` drops $\ge 1$ pt per seed; max drawdown **55.1%–74.7%**).
- `sphere_rawhead_wd0`: fails on most seeds (`2/10` at 100%, mean peak `85.60%`).
- `sphere_bounded_wd0`: **10/10** (and **40/40**), flat and stable (`0` drops $\ge 1$ pt, max drawdown `0.13%`).

Thus the paper's core diagnosis—weight decay destabilizes the spherical architecture—stands even with the paper text's normalized head (manifesting as massive mid-training collapses rather than missed peaks), while removing weight decay without the bounded head fails to generalize reliably.

### E. Coarse 1,000-epoch peak logging hides severe transient collapses
Evaluating every 5 epochs ([results/instability.csv](../results/instability.csv)) shows that **LayerNorm with uniform attention** also suffers sharp transient post-Test-99 drops (`6–33` drops $\ge 1$ pt per seed, max drawdown **35.1%–83.2%**). On the paper's 21-checkpoint grid these spikes are mostly invisible (only seed 8's `96.45%` final accuracy catches one).

---

## 3. Drawbacks and limitations

### Paper and claim limitations
1. **Peak-over-coarse-grid reporting:** Taking only the maximum across 21 checkpoints (every 1,000 epochs) conceals severe late-epoch instability in both `ln_wd1` and `sphere_bounded_wd1`.
2. **Low statistical power at $n=10$ and $\lambda=1$ success rate:** At $n=10$, `3/10` vs. `6/10` is not statistically distinguishable (Fisher $p = 0.370$). Our 30-seed extension (`7/30` = `23.3%`, 95% CI `[9.9%, 42.3%]`) excludes `60%`, indicating the paper's `6/10` figure is optimistic on our stack.
3. **Overstated "completely bypasses the grokking delay" framing:** At LR `1e-4`, LayerNorm still exhibits a +700 to +2,985 epoch onset lag (and 4k–13k epoch `Test-99 - Train-99` gap), while Sphere $\lambda=0$ already avoids the delay with learned attention.
4. **Provenance gaps in the original release:** Unpinned software dependencies, no published raw Table 3 logs, $\beta_2$ mismatch between Table 1 (`0.999`) and Table 3 (`0.98`), and the raw-vs-normalized head mismatch in $\lambda=1$.
5. **Narrow experimental scope:** One synthetic modular-addition task ($\mathbb{Z}_{113}$), a 1-layer 227k-parameter transformer, full-batch AdamW at LR `1e-4`, and uniform attention still retains learned positional embeddings (not a pure permutation-invariant bag of words).

### Reproduction limitations
1. **Hardware and library differences:** Runs executed locally on an NVIDIA RTX 1000 Ada laptop GPU with PyTorch 2.15 / CUDA 13.2 in Docker rather than the authors' Colab L4 with unknown library versions. Over 20,000 steps, floating-point differences accumulate—as confirmed by our CPU sensitivity run P8 ([results/cpu_path.csv](../results/cpu_path.csv)), which gave `0/10` identical trajectories vs. GPU and shifted $\lambda=1$ from `3/10` to `4/10` (`98.70%` mean peak). Agreement is therefore evaluated on row aggregates rather than exact per-seed curves.
2. **Qualitative Figure 2 comparison:** Because the authors did not release raw Figure 2 histories, seed-2 comparisons rely on visual reads of the published PNGs (±0.03).
3. **Pre-registered verdict boundary:** Under our pre-registered rules, falsification route (iii) required `sphere_rawhead_wd1` to fail C1 on seeds 1–10 *and* be excluded by P6. Because seeds 1–10 passed C1, the mechanical verdict is `verified` despite the lower 30-seed hit rate (`23.3%` vs. `60%`); both facts are reported side by side rather than hidden behind the verdict label.
