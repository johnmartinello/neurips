---
license: cc-by-4.0
pretty_name: "Grokking with uniform vs. learned attention: training curves and weights (arXiv:2603.05228 reproduction)"
language:
  - en
tags:
  - grokking
  - modular-arithmetic
  - training-dynamics
  - mechanistic-interpretability
  - reproducibility
  - neurips-2026
  - arxiv:2603.05228
size_categories:
  - 100K<n<1M
configs:
  - config_name: per_run
    data_files: data/per_run.csv
    default: true
  - config_name: curves_dense
    data_files: data/curves_dense.csv
  - config_name: curves_faithful
    data_files: data/curves_faithful.csv
---

# Grokking with uniform vs. learned attention: every training curve and final weight

This is the open artifact from our reproduction of Table 3 / Figure 2 of **[The Geometric Inductive Bias of Grokking](https://arxiv.org/abs/2603.05228v3)** (Alper Yıldırım, NeurIPS 2026), made for the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon. It contains every training run we did, including runs that failed to generalize. Each run comes with its full accuracy (and, on the dense grid, loss) curve, its exact configuration and environment, and its final weights.

- **Reproduction Space (protocol, verdict, logs):** [johnlmao/neurips26-repro-2603-05228](https://huggingface.co/spaces/johnlmao/neurips26-repro-2603-05228)
- **Interactive explainer:** [johnlmao/neurips26-explainer-2603-05228](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2603-05228)
- **Agent trace:** [johnlmao/neurips26-trace-2603-05228](https://huggingface.co/datasets/johnlmao/neurips26-trace-2603-05228)

The paper publishes no raw Table 3 histories, and its Figure 2 logs only every 1,000 epochs. This dataset adds curves logged every 5 epochs, with train and test evaluated after the same update. It also adds the matched learned-attention runs and both output heads for the sphere models, so questions like "when does test accuracy start rising relative to training accuracy?" can be answered without re-training.

## Task and model (shared by every run)

- **Task:** `(a + b) mod 113` on all 12,769 pairs. Each seed draws its own random split: 3,830 train and 8,939 test pairs (`random.Random(seed).shuffle`, first 30% train).
- **Model:** a 1-layer transformer over the sequence `[a, b, =]` with learned positional embeddings. `d_model` 128, 4 heads of size 32, a ReLU MLP of width 512, and the readout at the `=` position.
- **Training:** AdamW, LR 1e-4, β=(0.9, 0.98), full batch, 20,000 epochs (the `ext100k` runs go up to 100,000 epochs).
- **Attention:** `uniform` fixes every attention score to zero, so each token gets weight 1/3. `learned` uses standard scaled dot-product attention with no mask.

| `condition` | normalization | output head | weight decay | role |
|---|---|---|---:|---|
| `ln_wd1` | LayerNorm | raw linear | 1.0 | Table 3 row 1 |
| `sphere_rawhead_wd1` | sphere (L2) | raw linear | 1.0 | Table 3 row 2, as run by the authors' code |
| `sphere_bounded_wd0` | sphere (L2) | bounded: 10·cosine | 0.0 | Table 3 row 3 |
| `sphere_bounded_wd1` | sphere (L2) | bounded: 10·cosine | 1.0 | Table 3 row 2, as described in the paper text |
| `sphere_rawhead_wd0` | sphere (L2) | raw linear | 0.0 | completes the head × weight-decay factorial |
| `nonorm_wd1` | none | raw linear | 1.0 | extra model in the authors' notebook; not part of the claim |

## Run groups (`profile`)

| `profile` | implementation | conditions × attention | seeds | grid |
|---|---|---|---|---|
| `P2` | authors' notebook (commit `a73f13e`), unmodified | 4 Table 3 notebook models × uniform | 1–10 | faithful |
| `P5` | our reimplementation | 3 Table 3 rows × uniform | 1–10 | dense |
| `P3` | our reimplementation | `sphere_bounded_wd1`, `sphere_rawhead_wd0` × uniform | 1–10 | dense |
| `P4` | our reimplementation | 3 Table 3 rows × learned | 1–10 | dense |
| `P7a` | authors' notebook | 3 Table 3 rows × uniform (repeat of P2) | 1–3 | faithful |
| `P7b` | authors' notebook, upstream determinism flags only | `sphere_rawhead_wd1` × uniform | 1–10 | faithful |
| `P6` | authors' notebook | 3 Table 3 rows × uniform | 11–40 | faithful |
| `ext100k` | our reimplementation | `ln_wd1` × learned, P4 seeds without test ≥ 99% by epoch 20,000 | as selected | dense, up to 100k epochs |
| `P8` | authors' notebook on CPU | `sphere_rawhead_wd1` × uniform | 1–10 | faithful |

Our reimplementation was tested against the authors' code before any run. On CPU it gave identical initial parameters, identical losses and bitwise-identical final weights after 200 steps. In the GPU smoke test it gave identical results at every shared checkpoint. The **faithful** grid is the paper's 21 checkpoints (every 1,000 epochs plus epoch 19,999). The **dense** grid evaluates every 5 epochs plus epoch 19,999 (4,001 points) and contains every faithful checkpoint. Evaluating more often only adds forward passes and does not change training; the reproduction checks that P5 matches P2 at the shared checkpoints.

## Files

| path | contents |
|---|---|
| `data/per_run.csv` | one row per run: configuration plus every pre-registered metric |
| `data/curves_dense.csv` | one row per (run, logged epoch) on the dense grid (P5, P3, P4, ext100k) |
| `data/curves_faithful.csv` | one row per (run, logged epoch) on the faithful grid (P2, P7, P6, P8) |
| `runs/<profile>/<run_id>.json` | the raw run record (`gg-run/v1`): full spec and its SHA-256, code hashes, software/hardware environment, determinism flags, full history |
| `weights/<profile>/<run_id>.safetensors` | final weights after the last epoch |
| `SHA256SUMS` | SHA-256 of every file above |

Run IDs look like `{impl}__{condition}__{attention}__s{seed:02d}`, with `__e{epochs}` appended when a run is not 20,000 epochs long. The `runs/` and `weights/` folders are named after the internal profile names: `faithful` = P2, `timing` = P5, `heads` = P3, `matched` = P4, `repeat/det` = P7a, `repeat/upstream_flags` = P7b, `extended` = P6, `ext100k`, `cpu_path` = P8.

### `curves_dense.csv`

`profile, run_id, condition, norm, head, weight_decay, attention, seed, epoch, train_correct_pre, train_correct, test_correct, train_acc, test_acc, train_loss, test_loss`

- `epoch` is the 0-based index of the update just applied.
- `train_correct`, `test_correct` (out of 3,830 and 8,939), `train_loss` and `test_loss` (mean cross-entropy) are evaluated **after** that update, so train and test are aligned.
- `train_correct_pre` is the training count from the logits computed *before* the update, as the authors' logging does.

### `curves_faithful.csv`

`profile, run_id, condition, norm, head, weight_decay, attention, seed, device, determinism, epoch, train_correct_pre, test_correct, train_acc_pre, test_acc`

These are exactly what the authors' `train_model` returns. Training accuracy comes from the pre-update logits and test accuracy after the update, a one-update misalignment. The integer counts are recovered from the notebook's float32 accuracies.

### `per_run.csv` (main columns)

- **Peak and final accuracy.**
  - `grid_peak_test_acc` / `grid_peak_test_correct`: the **Table 3 metric**, the maximum test accuracy over the faithful grid.
  - `success_100`: true if the faithful-grid peak is exactly 8,939/8,939.
  - `dense_peak_test_acc`: the dense-grid peak, reported separately and never substituted for the Table 3 metric.
  - `final_test_acc`: accuracy at the last logged epoch, which is 19,999 (for `ext100k`, the epoch where training stopped).
  - `test_acc_at_{5000,10000,15000,19999}`: accuracy at those epochs, blank if not logged (`ext100k` does not log epoch 19,999).
- **Timing (on each run's own grid; blank when not reached).**
  - `train_99`, `test_99`, `train_100`, `test_100`: the first logged epoch at or above each threshold. On the faithful grid, these move in 1,000-epoch steps, and training accuracy is the pre-update value (`train_acc_alignment` says which).
  - `gap_99` = `test_99 − train_99`.
  - Dense grid only: `test_rise_onset`, the first logged epoch where test accuracy is ≥ 0.10 and gains ≥ 5 points within the next 100 epochs (the author's camera-ready definition), plus `onset_minus_train_99` and `test_acc_at_train_99`.
- **Instability after test accuracy first reaches 99%.**
  - `drops_ge_1pt_after_test99`: drops of at least 1 point.
  - `max_drawdown_after_test99`: the largest drop.
  - `frac_at_100_after_test99`: the fraction of later checkpoints at exactly 100%.
- **Bookkeeping:** `profile`, `sub`, `impl` (`upstream`, the authors' notebook, or `ours`), `grid`, `device`, `determinism` (`full` or `upstream_flags`), `n_evals`, `last_logged_epoch`, `stop_reason` (`max_epochs` or `early_stop`) and `runtime_s`.

## How the data was produced

All runs were trained in one pinned Docker image: `python:3.12-slim` pinned by digest, PyTorch 2.15.0 with CUDA 13.2, and the full `pip freeze` in the reproduction Space. GPU runs used an NVIDIA RTX 1000 Ada Generation Laptop GPU (6 GB), one run at a time, with deterministic algorithms enabled (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, TF32 off), except P7b. The authors used a Colab L4, so individual trajectories need not match theirs bitwise. Every run record lists its exact software versions, hardware, seed and runtime. The protocol was pre-registered before any run; see `PROTOCOL.md` in the reproduction Space.

## Limitations

- These are runs from one reproduction on one machine. Seed-level outcomes, especially for the unstable λ=1 sphere rows, can change with hardware and library versions.
- The data covers only the paper's Table 3 setting (modular addition mod 113, one layer, LR 1e-4). It says nothing about other tasks, depths or learning rates.
- `nonorm_wd1` and P8 are descriptive extras and play no part in the verdict.

## License and attribution

The curves, tables and weights in this dataset are released under CC BY 4.0. They were produced by training runs we executed. The training code is the authors' notebook, [AlperYildirim1/geometric-grokking](https://github.com/AlperYildirim1/geometric-grokking/tree/a73f13ec9c5b5af6b8abee796956b0a52927e76a) at commit `a73f13e`, which has no license file, so it is **not** included here. It is referenced by pinned commit, and our reproduction fetches it at build time. If you use this data, please cite the paper:

```bibtex
@inproceedings{yildirim2026geometric,
  title     = {The Geometric Inductive Bias of Grokking},
  author    = {Y{\i}ld{\i}r{\i}m, Alper},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {arXiv:2603.05228}
}
```
