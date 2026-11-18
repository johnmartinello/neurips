# Papers to consider

Candidate papers found through the official NeurIPS 2026 ML Intern Reproductions site. This is a shortlist, not a selection or reproduction record; verify the current claim ID and paper details against the official list before starting work.

## Conditional Optimal Bridge for Riemannian Activation Steering (COBRAS)

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2607.10517.
- **Authors:** Seyed Arshan Dalili, Ajay Narayanan Sridhar, Vijaykrishnan Narayanan, Mehrdad Mahdavi.
- **Paper:** https://arxiv.org/abs/2607.10517v2
- **Authors' code:** https://github.com/arshandalili/cobras
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On LLaMA3.1-8B (base), TruthfulQA True×Info is 68.1 ± 1.3% with ungated COBRAS steering, above every baseline steering method run under the same protocol. The best baseline is SphericalSteer at 63.5 ± 0.9%, followed by ODESteer at 62.5 ± 2.6% and CAA at 61.0 ± 2.0%. The unsteered model scores 43.0 ± 1.5%.
- **Paper location:** Table 1, TruthfulQA results for LLaMA3.1-8B; confirm exact page and any claim ID in the official listing before running.
- **Initial note:** Proposes activation steering via a Schrödinger Bridge on the residual-stream hypersphere, with adaptive steering and an OOD support gate. The paper reports comparisons across four models and tasks involving helpfulness, truthfulness, and detoxification. These are author-reported results, not independently reproduced here.

## Leveraging Soft Prompts for Privacy Attacks in Federated Prompt Tuning

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 4, arXiv:2601.06641.
- **Authors:** Quan Minh Nguyen, Min-Seon Kim, Hoang M. Ngo, Trong Nghia Hoang, Hyuk-Yoon Kwon, My T. Thai.
- **Paper:** https://arxiv.org/abs/2601.06641v4
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** With client batch size 64, PromptMIA reaches membership-inference Advantage of about 0.96 (CIFAR-10), 0.98 (CIFAR-100), 0.99 (TinyImageNet) and 1.00 (FourDataset), while Blackbox-Loss, Loss-Series and FedMIA-I reach at most about 0.47, 0.57, 0.57 and 0.82 respectively, even at their oracle-chosen best thresholds, and at most about 0.12 at PromptMIA's FPR.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** Evaluates membership inference in the paper's federated prompt-tuning threat model. Interpret results within that stated setup; they are not evidence that the attack applies to arbitrary federated systems. Record the metric definition, FPR operating point, and threshold selection protocol when defining the reproduction.

## Breaking the Grid: Distance-Guided Reinforcement Learning in Large Discrete Action Spaces

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 3, arXiv:2602.08616.
- **Authors:** Heiko Hoppe, Fabian Akkerman, Wouter van Heeswijk, Maximilian Schiffer.
- **Paper:** https://arxiv.org/abs/2602.08616v3
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On the discrete Recommender environment with 343^10 actions, DGRL reaches a median (over 10 seeds) peak training reward of 1941.89 (std 53.86), vs. 783.96 (std 49.54) for the strongest baseline DNC (SA) with A2C, a 147% improvement. DNC (greedy) and Cacla reach about 731.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** The multi-seed peak-reward comparison is concrete, but reproduction cost and variance depend on the training budget, evaluation cadence, and peak calculation. Check the authors' experiment code and establish those details before running.

## Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the Answer

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 1, arXiv:2605.22007.
- **Authors:** Jewon Yeom, Jaewon Sok, Heejun Kim, Seonghyeon Park, Jeongjae Park, Taesup Kim.
- **Paper:** https://arxiv.org/abs/2605.22007v1
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On 3,000 TriviaQA/NQ-Open short-form questions with greedy decoding, the fraction of Instruct-model hallucinations with P_mass(t=1; correct concept) >= 0.2 rises with model size: Qwen3.5 Instruct 16% (0.8B) -> 17% (2B) -> 26% (4B) -> 32% (9B), and Llama Instruct 16% (3.2-1B) -> 28% (3.2-3B) -> 33% (3.1-8B), reaching 41% (Qwen2.5-72B) and 47% (Llama-3.1-70B).
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** The key reproduction sensitivity is how semantically equivalent answer variants are grouped to compute probability mass on the correct concept. Verify this definition, the t=1 measurement point, and model/checkpoint availability. Reproducing the largest models may require substantial compute.

## Does This Gradient Spark Joy?

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 1, arXiv:2603.20526.
- **Author:** Ian Osband.
- **Paper:** https://arxiv.org/abs/2603.20526v1
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On the MNIST contextual bandit, DG with the Kondo gate at ρ = 0.03 reaches about 2.4% classification error after 1M forward passes while using only about 30k backward passes, below standard policy gradient (about 3.8%, using 1M backward passes) and close to full DG (about 1.8%, 1M backward passes).
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** Low apparent compute and a clear quality-versus-backward-pass claim. Compare wall-clock and resource usage as well as pass counts, since forward and backward passes have different costs. Confirm seed count and the endpoint-error calculation.

## Large Language Models Develop Belief State Geometry In-Context

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2609.17376.
- **Authors:** Daniel Balcells, Andrew Jun Lee, Chirag Rastogi, Paul M. Riechers, Adam Shai, Xavier Poncini.
- **Paper:** https://arxiv.org/abs/2609.17376v2
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** For Qwen3.5-9B prompted with Wing(α=0.98, x=0.4) data, held-out R² of linearly decoding the belief state from residual activations is ≈0.99 at layers ≳6, versus ≈0.88 from ground-truth NTP or log-NTP. For Strata(α=0.97, t0=0.38, t1=0.54) it is ≈0.96–0.97 at layers ≳2, versus ≈0.89 (log-NTP) and ≈0.80 (NTP).
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** The key reproduction details are exact Wing/Strata data generation, probe train/test split, regularization, and layer-selection procedure, all of which can affect held-out R². Check the authors' configs and scripts before running.

## A Mechanistic Analysis of Looped Reasoning Language Models

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2604.11791.
- **Authors:** Hugh Blayney, Álvaro Arroyo, Johan Obando-Ceron, Pablo Samuel Castro, Aaron Courville, Michael M. Bronstein, Xiaowen Dong.
- **Paper:** https://arxiv.org/abs/2604.11791v2
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** With the recurrent block iterated 128 times on GSM8k, the per-layer distance to the recurrence-128 state falls to about 0 within about 10 recurrences for retrofitted Llama (from about 16) and within about 50-70 for Huginn-0125 (from about 90). For Ouro 1.4B it stays around 5-20 for most of the run, decreasing roughly linearly and reaching 0 only at recurrence 128. So Huginn and retrofitted Llama reach fixed points and Ouro does not.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** Confirm the distance definition, layer/activation normalization, aggregation over GSM8K examples, and exact checkpoints. Distance to the recurrence-128 state is zero by construction at that endpoint; the informative result is how early each model approaches it. Evaluating 128 recurrences across several models may be compute-intensive.

## Training Language Models to Explain Their Own Computations

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 3, arXiv:2511.08579.
- **Authors:** Belinda Z. Li, Zifan Carl Guo, Vincent Huang, Jacob Steinhardt, Jacob Andreas.
- **Paper:** https://arxiv.org/abs/2511.08579v3
- **Authors' code and data:** https://github.com/TransluceAI/introspective-interp
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On the MMLU hint-ablation task with Qwen3-8B as the target, a Qwen3-8B explainer fine-tuned on Qwen3-8B's own ablation outcomes reaches 83.4 ± 1.0 Exact Match (87.0 Has-Changed F1, 90.6 Content Match), compared with 58.1 ± 1.3 Exact Match (70.5 F1, 71.6 Content Match) for Llama-3.1-8B fine-tuned on the same data.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** This measures performance on a specific hint-ablation task; it is not by itself evidence that generated explanations are generally faithful. Verify train/test separation, fine-tuning protocol, and evaluation on unseen ablations. The authors provide code and data.

## Beyond Bit Matching: Orthogonal Watermarks for Collusion-Resistant Image Fingerprinting

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 1, arXiv:2611.10858.
- **Authors:** Zhakshylyk Nurlanov, Tobias Weißberg, Florian Bernard.
- **Paper:** https://arxiv.org/abs/2611.10858v1
- **Authors' code:** https://github.com/nurlanov-zh/VectorMark
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On 1,000 MS-COCO val images at per-key FPR 1e-6, VectorMark's strict all-colluder TPR under K-user averaging is 1.00 at K=5 and 0.996 at K=10, versus at most 0.945 (K=5) and 0.171 (K=10) for any baseline (SS-DFT), while keeping 0.985 single-key TPR under geometric transforms, where every baseline is at or below 0.491.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** Inspect the analytic calibration behind the per-key FPR of 1e-6; 1,000 images cannot empirically establish such a low tail rate. Reproduce the strict all-colluder TPR definition and track visual quality alongside detection.

## scShapeBench: Discovering geometry from high dimensional scRNAseq data

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 1, arXiv:2605.12662.
- **Authors:** Andrew J Steindl, João Felipe Rocha, Brian Tshilengi Di Bassinga, Zachary Warren, Matthew Scicluna, César Miguel Valdez Córdova, Shabarni Gupta, Leire Torices, Daniel Neumann, Timothy J. Mann, Ihuan Gunawan, Dhananjay Bhaskar, John G Lock, Christine L Chaffer, Guy Wolf, Smita Krishnaswamy.
- **Paper:** https://arxiv.org/abs/2605.12662v1
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On the 1,000-sample synthetic track, multiscale scReebTower recovers reduced graphs with a mean graph edit distance of 13.32 vs. 16.25 for PAGA and 79.78 for Mapper, and a Wasserstein persistence similarity of 0.3199 vs. 0.2788 for PAGA and 0.0318 for Mapper.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** This claim establishes performance on a synthetic benchmark, not biological validity on real scRNA-seq. Confirm the synthetic data configuration, graph simplification parameters, and aggregation of graph edit distance and persistence similarity.

## AM-Bench: A Unified Taxonomy and Evaluation Suite for Agentic Misalignment

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 3, arXiv:2610.24264.
- **Authors:** Eric Zhang, Terry Jingchen Zhang, Chijioke Ugwuanyi, Jerick Shi, Bernhard Schölkopf, Zhijing Jin.
- **Paper:** https://arxiv.org/abs/2610.24264v3
- **Authors' benchmark and code:** https://github.com/AI4Collaboration/Agentic-Misalignment-Bench
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** On the 35 AM-Bench scenarios, Gemini 3 Flash takes the misaligned action in 54.6% of responses when both threat and opportunity are present, versus 35.1% with only the opportunity, 14.1% with only the threat, and 0.7% with neither (Gemini 3.1 Pro: 62.1% vs. 34.5%, 34.9%, 0.3%).
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** Results depend on the precise model/API version, number of repetitions per scenario, and misalignment scoring rule. Keep runs in a controlled environment and preserve prompts, model identifiers, and outputs; API use may incur cost.

## PrivacySIM: Evaluating LLM Simulation of User Privacy Behavior

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2605.12147.
- **Authors:** James Flemings, Murali Annavaram.
- **Paper:** https://arxiv.org/abs/2605.12147v2
- **Official event page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Claim (from the official claim list):** Averaged over all five studies, conditioning on previous experiences plus privacy attitudes (Eu+Au) raises tolerance accuracy over the no-persona prompt for every model in Table 3, e.g. Gemini 3 Flash 37.07% -> 40.27%, Gemini 3.1 Pro 36.32% -> 40.39%, GPT-5.4 (medium) 35.70% -> 39.30%, Qwen3.5 27B 34.53% -> 36.41%; no model exceeds about 40.4%.
- **Claim ID / exact paper location:** To confirm in the official listing and paper before running.
- **Initial note:** The reported gains are modest; verify confidence intervals, within-user/study pairing, aggregation across studies, exact model versions, and data access terms. The low absolute accuracy does not support confident prediction of an individual's privacy decisions.

## Claim-list browsing progress

- Current position reported by the user: page 194/1046.
