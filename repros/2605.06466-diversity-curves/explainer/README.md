---
title: Same Shape, Different Size
emoji: 🕸️
colorFrom: gray
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: How Diversity Curves compare graphs across different sizes
tags:
  - explainer
  - graph-ml
  - neurips-2026
  - arxiv:2605.06466
---

# Same Shape, Different Size: how Diversity Curves compare graphs of any size

A single-screen interactive explainer for **[Diversity Curves for Graph Representation Learning](https://arxiv.org/abs/2605.06466v2)** (NeurIPS 2026, Katharina Limbeck, Nadja Häusermann, Martin Carrasco, Guy Wolf, and Bastian Rieck), created for the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon's *Best Explainer* category.

- **Live Interactive Explainer Space:** [johnlmao/neurips26-explainer-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466)
- **Full Reproduction Space (`verified`):** [johnlmao/neurips26-repro-2605-06466](https://huggingface.co/spaces/johnlmao/neurips26-repro-2605-06466)
- **Agent Trace Dataset:** [johnlmao/neurips26-trace-2605-06466](https://huggingface.co/datasets/johnlmao/neurips26-trace-2605-06466)

## Why I chose this concept

What I liked about this paper is that it tackles a simple problem in a fundamental structure (graphs) that can be framed in pure geometry, and the solution it proposes is simple, effective, and shows that interdisciplinarity remains an important part of computer science research.

## How the page explains it

The whole explainer fits on one screen with a 6-tab bar at the top (keyboard shortcuts `0`–`5` or `←`/`→`), starting with an overview, progressing through four interactive views, and closing with a searchable glossary:

0. **Overview.** Presents the premise of the paper (the size-sensitivity problem, coarsening/upsampling diversity curves, and the expressivity bonus) alongside **Intuition** and **Paper** columns, plus the verified Table 1 Silhouette Score chart (`0.423 ± 0.034` vs. `0.284 ± 0.044` for the shortest-path kernel; `10/10` regenerated datasets passing).
1. **1 · Size Trap.** Shows three live graphs sampled from the paper's exact Appendix D.2.1 parameters: a small graph `A₁` ($n=10$), a much larger graph `A₂` ($n=26$) from the *same* family, and a small graph `B` ($n=10$) from a *different* family. Below them, the paper's uncoarsened **Spread Function** baseline $\operatorname{Div}(tG)$ ($t \in [1, 5]$, Table S.1 Silhouette `0.033`) climbs toward $|G| = n$, causing `A₁` and `B` to crowd near $10$ while `A₂` shoots toward $26$.
2. **2 · Spread.** Zooms into an editable 8-node graph to demystify Eq. (1): $\operatorname{Div}(G) = \sum_{x \in X} \frac{1}{\sum_{y \in X} \exp(-d(x, y))}$. Hovering any node colors the graph by shortest-path hops $d(x, y)$ and shows its effective weight $w(x) \in (0, 1]$ live. Clicking any edge cuts it and clicking two nodes toggles an edge, letting you feel why crowded cliques count for fewer effective nodes than sparse paths or isolated components.
3. **3 · Diversity Curve.** Switches the $x$-axis from distance scale $t$ to **matched cardinality $i = 1 \dots 29$**. Scrubbing the slider, dragging on the chart, or hitting **Play** morphs `A₁`, `A₂`, and `B` in real time using the paper's exact non-adjacent random **edge contraction** (for $i < n$), balanced **node upsampling** (for $i > n$), and connected-component linear interpolation (Theorem 2). The $R = 3$ averaged curves align `A₁` and `A₂` while separating `B`.
4. **4 · Expressivity.** Addresses the natural question *"doesn't contracting edges throw away structure?"* using the paper's exact Appendix C.5 counterexamples: **Theorem 3** (House vs. $K_{2,3}$, identical spread `2.388` at $n=5$, separated at $n=4$ with means `2.082` vs. `2.020`) and **Proposition 3** (two 6-node graphs that fool both 1-WL and raw spread at `2.657`, separated after a single edge contraction). Clicking or hovering any edge (or deck chip) shows the resulting $(n-1)$-node contracted graph and its exact spread.
5. **Glossary.** Searchable, filterable reference of all 26 acronyms, graph models & datasets (`ER`, `RP`/`RPG`, `SBM`, `RG`, `MANTRA`, `TU Datasets`), baselines (`SP Kernel`, `WL-OA`, `NetLSD`, `FEATHER`, `SpectralZoo`, `PH`/`VR`, `TopER`), math symbols (`Div(G)`, `G/e`), and evaluation/expressivity concepts (`Silhouette Score`, `1-WL`, `BREC`, `GNN`, `CV`/`k-NN`, `PCA`/`MDS`).

## Simplifications & fidelity notes

- **Exact browser math:** Shortest-path distances, Eq. (1) spread, non-adjacent random edge contraction, balanced node upsampling, connected-component linear interpolation, and Theorem 3 / Proposition 3 contraction decks are computed live in-browser with zero backend (`explainer/math.js`), verified against NumPy/NetworkX to `< 1e-12` (`node explainer/test_math.mjs`).
- **Focused pair view:** Pill 1 and Pill 3 display a representative 3-graph comparison (`n = 10` vs. `n = 26` across 4 selectable family pairs) rather than all 240 graphs at once, while displaying the exact 240-graph verified Table 1 Silhouette numbers alongside.
- **Deterministic seeded layouts:** Random geometric (`RG`) graphs use their true 2D unit-square coordinates; `ER`, `RP`, and `SBM` use lightweight deterministic spring layouts, and merged supernodes move to their mass-weighted midpoint during coarsening so morphing stays visually stable.

Zero build step and zero runtime dependencies beyond Google Fonts (with local system font fallbacks).
