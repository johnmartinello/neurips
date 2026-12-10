# Results summary — arXiv:2603.05228 Table 3 / Figure 2

_Generated 2026-12-10T16:13:51+00:00 by `scripts/analyze.py` from 249 complete run records._

## Verdict: `verified`

- LayerNorm, lambda=1 (code-faithful head) and lambda=0 rows are C1-consistent; C2 equivalence passed; C4 supported for LayerNorm; lambda=1 row not nondeterminism-sensitive (P7)

## Table 3 (P2: authors' code, seeds 1–10, 20,000 epochs, 1,000-epoch grid)

| Table 3 row | Paper mean peak | Ours mean peak | Ours 95% CI | Paper 100% | Ours 100% | Fisher p | C1 consistent | Exact | Seeds 11–40 |
|---|---|---|---|---|---|---|---|---|---|
| LayerNorm Baseline (WD=1.0) | 100.00% | 100.00% | [100.00, 100.00] | 10/10 | 9/10 | 1.000 | True | False | 28/30 |
| Bounded Sphere (lambda=1.0) | 97.65% | 98.73% | [97.33, 99.76] | 6/10 | 3/10 | 0.370 | True | False | 7/30 |
| Bounded Sphere (lambda=0.0) | 100.00% | 100.00% | [100.00, 100.00] | 10/10 | 10/10 | 1.000 | True | True | 30/30 |

## Criteria

- **C2 equivalence (CPU, 200 steps, 6 conditions):** passed
- **C3 output-head attribution (λ=1 failures):** paper_attribution_stands; table in `heads_factorial.csv`
- **C4 matched control (uniform earlier than learned, Test-99, ≥ 9/10 needed):** ln_wd1: 10/10 (learned censored 10, uniform censored 0); sphere_rawhead_wd1: 6/10 (learned censored 3, uniform censored 2); sphere_bounded_wd0: 6/10 (learned censored 0, uniform censored 0)
- **C5 test-rise onset ≤ Train-99 (≥ 9/10 needed):** ln_wd1: 0/10; sphere_rawhead_wd1: 10/10; sphere_bounded_wd0: 10/10
- **P7(a) determinism repeat identical to P2:** 9/9
- **P7(b) upstream flags only (λ=1):** 10/10 identical to P2, 0 success flips; λ=1 C1 consistency on P7(b): True
- **P5 (our code) vs P2 (authors' code) at the 21 shared checkpoints:** 30/30 identical
- **P8 CPU vs GPU (λ=1):** 0/10 histories identical; success agrees in 9
- **ext100k first 20k epochs identical to P4:** 10/10

## Success rates incl. extended seeds

| Row | Seeds 1–10 | Seeds 11–40 | Seeds 1–40 |
|---|---|---|---|
| ln_wd1 | 9/10 [0.55, 1.00] | 28/30 [0.78, 0.99] | 37/40 [0.80, 0.98] |
| sphere_rawhead_wd1 | 3/10 [0.07, 0.65] | 7/30 [0.10, 0.42] | 10/40 [0.13, 0.41] |
| sphere_bounded_wd0 | 10/10 [0.69, 1.00] | 30/30 [0.88, 1.00] | 40/40 [0.91, 1.00] |

## Figure 2 (seed 2): key features, paper (visual read of the PNG, ±0.03) vs. our P2 run

_Qualitative only: per-seed trajectories are not expected to match across hardware (PROTOCOL.md §2, §8)._

| Condition | Feature | Paper (visual read) | Ours (P2, seed 2) |
|---|---|---|---|
| ln_wd1 | train_ge_0.99_epoch | 2000 | 3000 |
| ln_wd1 | test_at_1000 | 0.06 | 0.056 |
| ln_wd1 | test_at_2000 | 0.31 | 0.295 |
| ln_wd1 | test_at_5000 | 0.82 | 0.9406 |
| ln_wd1 | test_ge_0.99_epoch | 8000 | 6000 |
| ln_wd1 | test_1.0_epoch | 9000 | 9000 |
| sphere_rawhead_wd1 | train_at_5000 | 0.83 | 0.7687 |
| sphere_rawhead_wd1 | test_at_5000 | 0.44 | 0.3485 |
| sphere_rawhead_wd1 | test_at_10000 | 0.925 | 0.7056 |
| sphere_rawhead_wd1 | test_first_ge_0.99_epoch | 13000 | 14000 |
| sphere_rawhead_wd1 | test_1.0_epochs | [17000, 19000] | [19000, 19999] |
| sphere_rawhead_wd1 | test_final | 0.955 | 1.0 |
| sphere_rawhead_wd1 | oscillates_after_15000 | true | false |
| sphere_bounded_wd0 | train_at_2000 | 0.99 | 0.9945 |
| sphere_bounded_wd0 | test_at_2000 | 0.73 | 0.7287 |
| sphere_bounded_wd0 | test_1.0_epoch | 3000 | 5000 |

## Training time (sum of per-run training loops, minutes)

| Profile | Minutes |
|---|---|
| P2 | 107.8 |
| P5 | 98.7 |
| P3 | 65.5 |
| P4 | 119.4 |
| P7a | 21.2 |
| P7b | 23.4 |
| P6 | 206.4 |
| ext100k | 143.6 |
| P8 | 253.7 |

## Figures

![table3_peaks.png](figures/table3_peaks.png)
![figure2_comparison.png](figures/figure2_comparison.png)
![uniform_curves_all_seeds.png](figures/uniform_curves_all_seeds.png)
![uniform_curves_first5k.png](figures/uniform_curves_first5k.png)
![onset_vs_train99.png](figures/onset_vs_train99.png)
![uniform_vs_learned.png](figures/uniform_vs_learned.png)
![heads_factorial.png](figures/heads_factorial.png)
![extended_success.png](figures/extended_success.png)
![ln_learned_100k.png](figures/ln_learned_100k.png)

