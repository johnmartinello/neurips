# NeurIPS 2026 ML Intern Reproductions

Independent, repeatable paper reproductions and interactive build entries prepared for the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon.

## Premise

For each selected NeurIPS 2026 paper from the official [claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers), this repository aims to independently verify (or falsify) its central table or figure using the authors' pinned code and exact stated protocol—recording every configuration, pinned dependency/container, complete run log (including failed attempts), automated verification tests, and PII-scrubbed agent trace—paired with a build-category artifact (such as an interactive explainer).

## Reproductions

| # | Paper | Claim Target | Verdict / Status | Hugging Face Spaces & Trace | Local Repo Links |
|---:|---|---|---|---|---|
| 1 | **Diversity Curves for Graph Representation Learning** (`arXiv:2605.06466v2`) | Table 1 & Table S.1 — Silhouette Score on 240 synthetic graphs (`ER`, `RP`, `SBM`, `RG`, $n = 10\text{–}29$) | **`verified`** · Submitted (exact 3-decimal match on all 8 Table 1 rows in Docker; 10/10 regenerated datasets pass) | [Reproduction Space](https://huggingface.co/spaces/johnlmao/neurips26-repro-2605-06466) · [Interactive Explainer Space](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2605-06466) · [Agent Trace Dataset](https://huggingface.co/datasets/johnlmao/neurips26-trace-2605-06466) | [README](./repros/2605.06466-diversity-curves/README.md) · [Protocol](./repros/2605.06466-diversity-curves/PROTOCOL.md) · [Summary](./repros/2605.06466-diversity-curves/results/summary_report.md) · [Explainer](./repros/2605.06466-diversity-curves/explainer/README.md) |
| 2 | **Finding Interpretable Prompt-Specific Circuits in Language Models (ACC++)** (`arXiv:2602.13483v3`) | Table 1 (8 task/model settings) & Appendix E Fig. 23 reference-circuit P/R/F1 | `pending` (pre-registered protocol, pinned Modal runner, and unit tests ready; awaiting cloud GPU execution) | Not yet published | [README](./repros/2602.13483-accpp/README.md) · [Protocol](./repros/2602.13483-accpp/PROTOCOL.md) |

## Repository Structure

- [`repros/`](./repros/) — Self-contained per-paper reproduction directories (each with `PROTOCOL.md`, `configs/`, pinned `env/`, `scripts/`, `tests/`, immutable `logs/`, `results/`, `artifacts/`, PII-scrubbed `traces/`, and optional build entries such as `explainer/`).
- [`papers-to-consider.md`](./papers-to-consider.md) — Candidate shortlist, selected paper slots (tracking the 5-paper-per-participant limit), and reproduction status notes.
