> **Historical document.** This is the pre-run research map written on Dec 9, 2026, before any experiment and before Amendment A1 in [PROTOCOL.md](../PROTOCOL.md) section 10. Some plans changed afterwards. The biggest change is the platform: local Docker with the RTX 1000 Ada GPU instead of Modal L4. See [README.md](../README.md) for what was actually run.

# Reproduction: *The Geometric Inductive Bias of Grokking* (`arXiv:2603.05228`)

**Event:** [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro)  
**Verdict:** `pending`. The protocol was pre-registered on Dec 9, 2026. **No experiment has been run yet.**  
**Planned execution platform:** Modal, NVIDIA L4 (the GPU recorded in the authors' Colab notebook). CPU is used for tests and the smoke profile.

## Official Claim

- **Claim card:** [`2603.05228.json`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2603.05228.json)
- **Paper:** [arXiv:2603.05228v3](https://arxiv.org/abs/2603.05228v3) (Alper Yıldırım, May 4, 2026)
- **Target:** Table 3 (p. 11) and Figure 2 (p. 12). This is the Uniform Attention Ablation on $\mathbb{Z}_{113}$ addition: peak test accuracy and the number of seeds reaching 100% within 20,000 epochs, over 10 seeds.

| Row (paper label) | Mean peak | Max peak | Seeds at 100% |
|---|---:|---:|---:|
| LayerNorm Baseline (WD=1.0) | 100.00% | 100.00% | 10 / 10 |
| Bounded Sphere ($\lambda=1.0$) | 97.65% | 100.00% | 6 / 10 |
| Bounded Sphere ($\lambda=0.0$) | 100.00% | 100.00% | 10 / 10 |

- **Official code (pinned):** [`AlperYildirim1/geometric-grokking`](https://github.com/AlperYildirim1/geometric-grokking) @ `a73f13ec9c5b5af6b8abee796956b0a52927e76a`. Table 3 comes from `Final_No_attention_all_models.ipynb`. It is fetched at runtime and not redistributed, because the repository has no LICENSE file.
- **Blocker on the claim card:** acceptance is "blocked pending historical head/configuration provenance and matched-control/learning-curve protocol". [PROTOCOL.md](../PROTOCOL.md) addresses both points (§3, §5 and §7).

## What the Pre-Run Research Found

1. **The exact Table 3 configuration can be recovered from the code.**
   - LR 1e-4; AdamW with β = (0.9, 0.98); 20,000 full-batch epochs.
   - Seeds 1–10, with a different train/test split per seed.
   - Evaluation every 1,000 epochs (21 checkpoints). "Peak" means the maximum over that grid.
2. **The output head of the λ=1.0 row does not match the paper text.**
   - The paper describes both sphere rows with an L2-normalized unembedding (τ = 10).
   - The code that produced the λ=1.0 row uses the raw unembedding.
   - The v2 errata says the uniform-attention results were not rerun.
3. **Table 3 does not settle the timing question.**
   - In Figure 2a (seed 2), train accuracy is ≈0.99 at epoch 2,000 while test accuracy is ≈0.31; test reaches 100% only around epoch 9,000.
   - The authors' camera-ready sweep, which uses different settings (β₂ = 0.999), reports a **+717-epoch** wait between memorization and the test rise at LR 1e-4 with uniform attention. With learned attention the wait is 44,567 epochs.
4. **Table 1 is not a matched control for Table 3.** Table 1 (learned attention) used β₂ = 0.999, a 200-epoch grid and a ">95%" threshold. A learned-attention run that matches Table 3's settings has to be added.
5. **Provenance gaps.** The authors ran on Colab L4. Their requirements are unpinned, and no raw Table 3 training histories were published.

## Reproduction Map (What Needs to Be Done)

Detailed definitions, profiles and pre-registered verdict rules are in [PROTOCOL.md](../PROTOCOL.md). The same plan in machine-readable form is in [configs/experiments.json](../configs/experiments.json).

### Phase 0 — Decisions to confirm before spending compute
- [ ] **Platform.** Recommended: Modal L4, ≈5–7 GPU-hours for the core profiles (estimated under $10). This also makes the entry eligible for *Best Reproduction on Modal*. Alternatives: the local RTX 1000 Ada GPU, or CPU for the smoke profile only.
- [ ] **Scope.** Recommended: core profiles P0–P5 and P7. Optional: P6 (seeds 11–40) and a 100k-epoch learned-attention extension.
- [ ] **Build-category entry** (required to compete for any award):
  - Recommended: an **open artifact**. A public dataset of every per-seed dense training curve, plus final weights, covering uniform vs learned attention × LayerNorm/sphere × output head × WD.
  - Optional: an **explainer** Space covering uniform "bag-of-tokens" attention, the spherical projection, and why test accuracy can lag train accuracy.
- [ ] **Hub repo names** (proposed): Space `johnlmao/neurips26-repro-2603-05228` and trace dataset `johnlmao/neurips26-trace-2603-05228`, plus an artifact dataset if chosen.

### Phase 1 — Environment setup
- [ ] Create a local `.venv/` (gitignored) with pinned controller dependencies: CPU torch, numpy, pandas, matplotlib, scipy, pytest and modal. Freeze them into `env/requirements-control.txt`.
- [ ] Authenticate Modal (`modal setup`). No Hugging Face token is needed for training, because there are no gated assets.
- [ ] Define the Modal image in `scripts/modal_app.py`: Python 3.12, a pinned PyTorch CUDA 12.x wheel and a pinned scientific stack. Mirror it in `env/Dockerfile`, and freeze `env/requirements.txt` with every package pinned to an exact version (`==`).
- [ ] Capture `env/hardware_manifest.json` on the first remote run: Python, torch, CUDA and cuDNN versions, GPU name, driver, CPU and RAM.
- [ ] Write `scripts/fetch_upstream.py`. It should:
  - clone upstream into `upstream/` with `-c core.autocrlf=false`;
  - check out `a73f13e`;
  - verify git blob `db806087…` for the Table 3 notebook;
  - log the result of the check.

### Phase 2 — Implementation (code only; no experiments)
- [ ] `scripts/upstream_table3.py` — the faithful harness. It should:
  - execute the pinned notebook's code cell without running its `__main__` block;
  - set `SAVE_DIR` and `DEVICE`, and loop over conditions × seeds;
  - save each returned history, peak and runtime as JSON under `results/raw/faithful/`, and upstream's per-seed plots under `artifacts/faithful/plots/`.
- [ ] `scripts/grokking.py` — the independent implementation. It should:
  - create parameters in the same order as upstream, so the same seed gives the same initial weights;
  - offer switches for normalization {layernorm, sphere, none}, head {raw, bounded τ = 10}, attention {uniform, learned} and weight decay;
  - evaluate train and test after the same update on the dense grid, recording integer correct counts and cross-entropy.
- [ ] `scripts/modal_app.py` — one L4 container per (profile, condition, seed). It should:
  - set the determinism flags from PROTOCOL.md §4;
  - return the history JSON and the full stdout;
  - write to a Modal Volume that is synced back to `results/raw/` and `logs/remote/`.
- [ ] `scripts/analyze.py` — computes:
  - the Table 3 metrics, together with Fisher exact tests, bootstrap CIs and sign tests;
  - the timing and instability metrics;
  - figures: a Figure 2 analogue for seed 2, curves for all seeds, and uniform vs matched learned attention;
  - outputs: `results/table3_comparison.csv`, `results/timing_summary.csv`, `results/verdict_summary.json` and `results.json`.
- [ ] `scripts/run_all.py` — the single entry point, following the 2605.06466 pattern.
  - Profiles: `test`, `smoke`, `faithful`, `heads`, `matched`, `timing`, `extended`, `repeat`, `analyze` and `full`.
  - Each step writes an immutable log under `logs/` and a line in `logs/runs_manifest.jsonl`.
- [ ] `scripts/scrub_pii.py` and `scripts/scrub_trace.py`, adapted from 2605.06466. They should cover home paths (including `c:/Users/<name>/`), the account name, emails and tokens.
- [ ] `tests/`, covering:
  - dataset sizes, labels, and per-seed splits identical to upstream;
  - uniform attention weights of exactly 1/3, and invariance to swapping a and b at the `=` position;
  - ‖Π_S(x)‖ = 1, and bounded-head logits within ±τ;
  - identical initial weights and matching losses for 200 steps vs upstream on CPU, for all Table 3 conditions;
  - the metric functions: grid peak, integer-count success, onset/Train-99/Test-99 and censoring.

### Phase 3 — Validate the pipeline (P0, P1)
- [ ] Run `run_all.py --profile test` on CPU. All tests must pass before any GPU run.
- [ ] Run `run_all.py --profile smoke` on CPU and in one Modal L4 container: 3 conditions × seed 1 × 2,000 epochs. Confirm that:
  - deterministic mode works on the L4;
  - the time per epoch is as expected;
  - log and JSON outputs are written correctly.

  Record the measured cost as an addendum to PROTOCOL.md §4, without changing the criteria.

### Phase 4 — Experiments (P2–P7)
- [ ] Run in this order:
  1. P2, the primary faithful Table 3 run;
  2. P5, timing (independent implementation);
  3. P3, output heads;
  4. P4, the matched learned-attention control;
  5. P7, repeatability;
  6. P6, extended seeds (optional).
- [ ] Never delete or overwrite failed or partial runs. Rerun under a new timestamp and keep both.

### Phase 5 — Analysis & verdict
- [ ] Apply criteria C1–C5 exactly as pre-registered. Report every seed, the power limits of n = 10, and every deviation.
- [ ] Write `results/summary_report.md`, the Figure 2 analogue, and the verdict with its reasons.

### Phase 6 — Package the Space (mapped to the submission form's automated checks)

| Form check | Where it will live |
|---|---|
| Public Space that names the paper | README front matter and arXiv link |
| Code other than `app.py` | `scripts/`, `tests/` |
| Environment (pinned) and exact environment | `env/requirements.txt` (all `==`), `env/Dockerfile`, Modal image definition |
| Results table in the README (paper vs ours) | README results table; `results.json` with `reported` / `measured` keys |
| Logs, including failed runs | `logs/` and `logs/runs_manifest.jsonl` |
| Verdict stated in the README | README header (must match the form) |
| Agent trace dataset | Raw `events.jsonl` from this Copilot session (includes tool calls), scrubbed of personal data, plus an optional VS Code chat export. Tags: `format:agent-traces`, `neurips-2026`, `arxiv:2603.05228` |
| No keys or personal data | `scripts/scrub_pii.py` reports 0 findings. No `/Users/<name>/` paths or email addresses (do not copy the paper's author email) |
| Falsification script (only if the verdict is falsified) | `scripts/analyze.py` and the exact profile command |

### Phase 7 — Publish & submit
- [ ] After explicit approval, upload the Space (no vendored upstream code), the trace dataset and the build entry with the `hf` CLI.
- [ ] Run the form's checklist (the `check_space` MCP tool or the web form) and fix any warnings.
- [ ] Write the main takeaway yourself. The rules disqualify takeaways that were clearly written by an agent.
- [ ] Record the agent and models used, how much human help there was, and whether other reproductions of this paper were consulted.
- [ ] Deadline: Dec 13, 2026, 23:59 AoE (= Dec 14, 11:59 UTC).

## Planned Directory Layout

```text
repros/2603.05228-geometric-grokking/
├── README.md                 # this map, later the results README
├── PROTOCOL.md               # pre-registered protocol (frozen before runs)
├── results.json              # after analysis (reported vs measured)
├── configs/experiments.json  # machine-readable plan and targets
├── env/                      # requirements-control.txt, requirements.txt, Dockerfile, hardware_manifest.json
├── scripts/                  # fetch_upstream, upstream_table3, grokking, modal_app, run_all, analyze, scrub_pii, scrub_trace
├── tests/                    # unit and upstream-equivalence tests
├── logs/                     # <UTC>_<profile>.log, remote/, runs_manifest.jsonl (immutable)
├── results/                  # raw/{faithful,heads,matched,timing,extended,repeat}/, figures/, CSVs, summary_report.md, verdict_summary.json
├── artifacts/                # gitignored large outputs (upstream plots, checkpoints)
├── traces/                   # dataset card and scrubbed trace (unscrubbed copies gitignored)
├── upstream/                 # gitignored; fetched at runtime by pinned SHA
└── explainer/                # optional build entry
```

## Logging & Record-Keeping Conventions

- **Local logs:** Every command writes one immutable log, `logs/<UTC>_<profile>[_n].log`. The header records the step, start time and command (with local paths anonymized); the footer records the exit code and elapsed time. Each command also appends one line to `logs/runs_manifest.jsonl`.
- **Remote logs:** Each remote container's stdout is saved as `logs/remote/<profile>/<condition>_seed<k>.log`.
- **Per-run history JSON** records:
  - the run settings: condition, seed, attention, normalization, head, WD, LR, betas, epochs and grid;
  - the code identity: the upstream commit and blob, or our git SHA;
  - the software and hardware: torch/CUDA versions, GPU and determinism flags;
  - timing: start and end times, and runtime;
  - for every checkpoint: `n_correct`, accuracy and loss.
- **Failed runs are kept.** Reruns get new timestamps.
- **The agent trace is kept separate** (in `traces/`) from the experiment logs.
