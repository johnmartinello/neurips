---
title: Uniform Attention and the Grokking Delay
emoji: 🧮
colorFrom: gray
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Does removing attention routing skip grokking?
tags:
  - explainer
  - grokking
  - mechanistic-interpretability
  - neurips-2026
  - arxiv:2603.05228
---

# Does removing attention routing remove the grokking delay?

An interactive, single-page explainer for Table 3 and Figure 2 of **[The Geometric Inductive Bias of Grokking](https://arxiv.org/abs/2603.05228v3)** (Alper Yıldırım, NeurIPS 2026). It was created for the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon's *Best Explainer* category. Every curve on the page comes from our reproduction runs; nothing is simulated.

- **Reproduction Space:** [johnlmao/neurips26-repro-2603-05228](https://huggingface.co/spaces/johnlmao/neurips26-repro-2603-05228)
- **Training curves and weights (open artifact):** [johnlmao/neurips26-grokking-curves-2603-05228](https://huggingface.co/datasets/johnlmao/neurips26-grokking-curves-2603-05228)
- **Agent trace:** [johnlmao/neurips26-trace-2603-05228](https://huggingface.co/datasets/johnlmao/neurips26-trace-2603-05228)

## Why I chose this concept

I found the premise very interesting, given that it is somewhat counterintuitive that deleting learned attention would lead the transformer architecture to generalize faster in this context.

## How the page explains it

The whole explainer fits on one screen with a 6-tab bar at the top (keyboard shortcuts `0`–`5` or `←`/`→`, plus `?step=0..5` deep links), styled in a borderless warm editorial palette (parchment, charcoal, and terracotta) driven entirely by our real reproduction data:

0. **Overview.** Summarizes the premise and three key findings alongside a borderless Table 3 dot-and-interval chart comparing the paper's 10-seed targets, our P2 10-seed runs, and our P6 30-seed extension with 95% Clopper–Pearson intervals.
1. **1 · Routing.** Pairs a live token-routing diagram of `[a, b, =] → (a + b) mod 113` (toggling between exact `1/3` uniform weights and real trained P4 seed-2 attention weights across the 4 heads and 4 test pairs) with the matched learned-vs.-uniform curves (C4) for LayerNorm, Sphere λ=0, and Sphere λ=1.
2. **2 · The Delay.** Full-width interactive train-vs.-test learning-curve explorer across all 5 conditions, attention modes, seeds 1–10 (or all 10 overlaid), and zoom (`20k`, `5k`, `1k`). Hovering or dragging scrubs exact accuracy at any epoch, and toggling **"Paper 1k grid"** hides the dense 5-epoch curve so you can see both the residual LayerNorm onset lag and the mid-training crashes the coarse grid misses.
3. **3 · Head × Decay.** Interactive 2×2 small-multiples matrix resolving the paper-vs.-code output-head mismatch (`{raw linear, normalized 10·cos} × {λ=1, λ=0}`), showing that the normalized head fixes λ=1's peak count (`10/10`) yet still suffers 55–75% crashes—leaving normalized head + `λ=0` as the only stable setup.
4. **4 · Scale.** Shows all 10 real `ext100k` LayerNorm learned-attention curves extended to 100,000 epochs alongside the P6 40-seed Clopper–Pearson forest plot and P8 CPU sensitivity check.
5. **Glossary.** Searchable, filterable 3-column reference covering the core mechanism, architecture, and evaluation concepts.

## Data and fidelity notes

- The curves come from `data/curves.json` (80 dense 20k runs), `data/ext100k.json` (10 dense 100k LayerNorm learned runs), `data/summary.json`, and `data/attention.json`. They are written directly by `scripts/analyze.py` from the 249 complete run records; nothing is simulated.
- The dense curves (every 5 epochs) come from our reimplementation, tested to be bitwise identical to the authors' notebook (commit `a73f13e`) on CPU and at all 21 shared checkpoints on GPU (30/30). The paper's grid (every 1,000 epochs) comes from the authors' code itself.
- Curves are downsampled to every 50 epochs (250 for `ext100k`) while preserving every 1,000-epoch checkpoint and every exact marker epoch (`Train-99`, `onset`, `Test-99`, `Test-100`).
- Settings are the paper's: learning rate 1e-4, AdamW β=(0.9, 0.98), full-batch training for 20,000 epochs, 10 seeds (plus 30 extended seeds in P6). Our GPU was an NVIDIA RTX 1000 Ada laptop GPU, not the paper's Colab L4.

## Run locally

The page is static and loads its data with `fetch`, so serve the folder over HTTP:

```bash
python -m http.server 8000   # from this folder
# open http://localhost:8000
```

The pure helper and data-consistency test suite runs with Node.js 18+:

```bash
node test_explainer.mjs   # from this folder
```

## Previews

| Overview (`?step=0`) | Routing (`?step=1`) |
|---|---|
| ![Overview](screenshots/00_overview.png) | ![Routing](screenshots/01_routing.png) |

| The Delay (`?step=2`) | Head × Decay (`?step=3`) |
|---|---|
| ![The Delay](screenshots/02_delay.png) | ![Head x Decay](screenshots/03_head_decay.png) |

| Scale (`?step=4`) | Glossary (`?step=5`) |
|---|---|
| ![Scale](screenshots/04_scale.png) | ![Glossary](screenshots/05_glossary.png) |

## Disclosure

The page was built by a VS Code Copilot agent (Claude Opus 5.5 for the initial prototype; Gemini 4 Neon for the borderless 6-tab editorial redesign, verification, and screenshots) working under the author's direction. The author reviewed the page and wrote the "Why I chose this concept" section.
