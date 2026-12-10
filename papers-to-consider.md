# Papers to consider

Candidate and selected papers found through the official NeurIPS 2026 ML Intern Reproductions site. Verify the latest claim card and paper details against the live official list before starting experiments.

## Reproduced papers (2/5)

1. **`2605.06466`** — *Diversity Curves for Graph Representation Learning* — **Verdict: `verified`** ([`repros/2605.06466-diversity-curves/`](./repros/2605.06466-diversity-curves/README.md); local Docker Linux Python 3.10.22; exact 3-decimal match on all 8 Table 1 rows + 10/10 regenerated-dataset seeds passing official falsification criteria).
2. **`2603.05228`** — *The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology* — **Verdict: `verified`** ([`repros/2603.05228-geometric-grokking/`](./repros/2603.05228-geometric-grokking/README.md); local Docker Linux Python 3.12 / RTX 1000 Ada; 249 complete runs; all pre-registered C1/C2/C4/P7 criteria met; published on Hugging Face Hub: [Space](https://huggingface.co/spaces/johnlmao/neurips26-repro-2603-05228), [Explainer](https://huggingface.co/spaces/johnlmao/neurips26-explainer-2603-05228), [Curves Dataset](https://huggingface.co/datasets/johnlmao/neurips26-grokking-curves-2603-05228), [Trace](https://huggingface.co/datasets/johnlmao/neurips26-trace-2603-05228)).

## Selected papers (4/5 — 1 slot open)

1. **`2605.06466`** — *Diversity Curves for Graph Representation Learning* (**Verdict: `verified`**)
2. **`2603.05228`** — *The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology* (**Verdict: `verified`**; submitted)
3. **`2602.08616`** — *Breaking the Grid: Distance-Guided Reinforcement Learning in Large Discrete Action Spaces*
4. **`2602.13483`** — *Finding Interpretable Prompt-Specific Circuits in Language Models* (ACC++)

## Finding Interpretable Prompt-Specific Circuits in Language Models (ACC++)

- **Status:** Selected (4/5).
- **Paper:** Version 3 (camera-ready NeurIPS 2026; claim card references v2 — Table 1 and core algorithm verified identical between v2 and v3), arXiv:2602.13483.
- **Authors:** Gabriel Franco, Lucas M. Tassis, Azalea Rohr, Mark Crovella.
- **Paper:** https://arxiv.org/abs/2602.13483v3 (claim card link: https://arxiv.org/abs/2602.13483v2)
- **Authors' code:** https://github.com/gaabrielfranco/finding-interpretable-circuits (pinned at commit `f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559`; standalone library: https://github.com/gaabrielfranco/accpp-tracer; original ACC NeurIPS 2025 baseline: https://github.com/gaabrielfranco/pinpointing-attention-causal-communication pinned at commit `2a33ff5a878d03cec5efa4986f9db706d397091b`). Note: the live claim card built from blinded v2 says no official code was found, but v3 unblinds the official repository.
- **Official event claim:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.13483.json
- **Claim (from the live official claim list):** Under the same tracing setup, ACC++ circuits for IOI in GPT-2 Small have 85 ± 1 nodes and 154 ± 3 edges versus 205 ± 2 nodes and 639 ± 9 edges for ACC, and across all 8 task/model settings ACC++ circuits are smaller (about 1.8× to 15× fewer nodes and 2× to over 100× fewer edges; the paper summarizes this as 2× to 10× smaller), while keeping precision/recall against reference circuits comparable to ACC.
- **Paper location:** Table 1, page 5 (supporting: Figures 18, 19, 23 in Appendix E of v2 / Figures 12–14 and 18 in Appendix E of v3).
- **Initial note:** Start with GPT-2 Small IOI (`n=256`, seed 0) as an explicitly partial profile, then complete all 8 Table 1 task/model settings (IOI/GP/GT on GPT-2 Small and Pythia-160M; IOI/GP on Gemma-2 2B) plus the 4 canonical reference-circuit precision/recall/F1 evaluations (GPT-2 Small IOI/GP/GT and Pythia-160M IOI). Pre-traced HF graphs are not yet published (upstream Issue #1 open), so both ACC and ACC++ are traced from scratch. Target execution platform: Modal (Linux, Python 3.10.17, GPU) to satisfy Gemma-2 2B memory (~25–30 GB ACC++; ~22 GB HDF5 SVD cache for original ACC), avoid upstream Windows `.split("/")` bugs, and match exact pinned `transformer-lens` versions across isolated ACC and ACC++ environments.

## The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology

- **Status:** Selected (4/5) · **Reproduced (`verified`) & Submitted** on Dec 10, 2026 in [`repros/2603.05228-geometric-grokking/`](./repros/2603.05228-geometric-grokking/README.md) (249 runs in Docker on RTX 1000 Ada; LayerNorm 9/10 mean 100.00%, Sphere λ=1 3/10 mean 98.73% [7/30 on seeds 11–40], Sphere λ=0 10/10 mean 100.00% [30/30 on seeds 11–40]; C4 LayerNorm 10/10, C5 LayerNorm 0/10, C3 normalized λ=1 hits 10/10 peak with 55–75% drawdowns; submitted via official form at commit `a20ec42d`, `complete: true`).
- **Paper:** Version 3, arXiv:2603.05228.
- **Author:** Alper YILDIRIM.
- **Paper:** https://arxiv.org/abs/2603.05228v3
- **Authors' code:** https://github.com/AlperYildirim1/geometric-grokking (pinned at commit `a73f13ec9c5b5af6b8abee796956b0a52927e76a`)
- **Official event claim:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2603.05228.json
- **Claim (from the live official claim list):** Reproduce whether removing data-dependent attention routing permits direct modular-addition generalization, retaining the spherical-with-decay failure and timing limitations. Table 3 reports mean peak test accuracy 100% for uniform LayerNorm and spherical weight decay 0 (each 10/10 reaching 100%), while spherical weight decay 1 has mean peak 97.65% (only 6/10 reaching 100%).
- **Paper location:** Table 3 (§4.2, p. 11) and Figure 2 (p. 12) of v3.
- **Initial note:** Small 1-layer Transformer (width 128, 4 heads of dim 32, ReLU MLP width 512, full-batch AdamW); full local execution time and memory are unverified. The official card blocks reproduction pending historical code/configuration provenance and matched-control/learning-curve protocol. Compute exact held-out accuracy, per-seed peak within a fixed horizon, and aligned train/test onset curves separately; do not conflate average per-run peak with final or fixed-checkpoint accuracy.
- **Research note (Dec 9, 2026):** Table 3 was generated by `Final_No_attention_all_models.ipynb` (LR 1e-4, AdamW β=(0.9, 0.98), 20k epochs, evaluation every 1,000 epochs, seeds 1–10 with per-seed splits; Colab L4). In that code the "Bounded Sphere (λ=1.0)" row uses the raw unembedding, whereas the paper describes a normalized τ=10 head. The upstream repo has no LICENSE file, so fetch the code at runtime instead of vendoring it. See the protocol for the matched learned-attention control and the timing plan.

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

- **Status:** Selected (4/5).
- **Paper:** Version 3, arXiv:2602.08616.
- **Authors:** Heiko Hoppe, Fabian Akkerman, Wouter van Heeswijk, Maximilian Schiffer.
- **Paper:** https://arxiv.org/abs/2602.08616v3
- **Authors' code and data:** https://github.com/HeikoFHH/Distance-Guided-RL (pinned at commit `09eb81fe6ec911c5fac1b1267ac1e17a7aad480e`)
- **Official event claim:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.08616.json
- **Claim (from the official claim list):** On the discrete Recommender environment with 343^10 actions, DGRL reaches a median (over 10 seeds) peak training reward of 1941.89 (std 53.86), vs. 783.96 (std 49.54) for the strongest baseline DNC (SA) with A2C, a 147% improvement. DNC (greedy) and Cacla reach about 731.
- **Paper location:** Table 9 (continuation of Table 8), page 33; hyperparameters in Appendix D.3.
- **Initial note:** The official task compares DGRL and DNC (SA) across 10 seeds each; the other two table baselines require additional runs. The released recommender data include the 343-item dataset, selected with `--small_data True`; the default uses 500 items, and `--n_actions 10` is needed for the claim. The repository does not include the original experiment configurations or results. Resolve the exact tuned settings, peak aggregation and evaluation cadence before running. The authors report 56-thread, 64 GB RAM nodes with RTX 4090 GPUs and 2–24 hours depending on algorithm and environment; the Recommender-specific runtime and local hardware feasibility are unknown.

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

- **Status:** Option to consider; removed from selected slots.
- **Paper:** Version 2, arXiv:2609.17376.
- **Authors:** Daniel Balcells, Andrew Jun Lee, Chirag Rastogi, Paul Riechers, Adam Shai, Xavier Poncini.
- **Paper:** https://arxiv.org/abs/2609.17376v2
- **Authors' code:** https://github.com/andrewjlee0/belief-state-geometry-in-context (pinned at commit `b9bd5601da0f445f3f86ce2a1689646f5c91b024`)
- **Official event claim:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2609.17376.json
- **Claim (from the live official claim list):** In pinned Figures 5/26, Wing residual→belief R² is approximately 0.99 versus NTP→belief approximately 0.88, while solid log-NTP→belief is also approximately 0.99 (so the imported Wing claim of improvement over both baselines is not supported by these curves). Strata residual→belief is approximately 0.96–0.97 versus log-NTP approximately 0.89 and NTP approximately 0.80.
- **Paper location:** Figure 5 (bottom row), page 9 (all parametrizations and LLMs in Appendix L).
- **Initial note:** Fit per-sequence linear probes on the final 5,000 positions of 20,000-token HMM sequences (20% fit / 80% held-out) across 10 sequences for Qwen3.5-9B, comparing residual activations, ground-truth NTP, and log-NTP by layer. Reported Section 5 probe cost is ~1 GPU-hour per LLM (intervention sweep is outside scope).

## A Mechanistic Analysis of Looped Reasoning Language Models

- **Status:** Excluded (listed in `data/skipped.json` on the live official claim-list Space as of Dec 3, 2026).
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

- **Status:** Option to consider; removed from selected slots (blocked on unreleased author code/weights).
- **Paper:** Version 1, arXiv:2611.10858.
- **Authors:** Zhakshylyk Nurlanov, Tobias Weißberg, Florian Bernard.
- **Paper:** https://arxiv.org/abs/2611.10858v1
- **Authors' repository:** https://github.com/nurlanov-zh/VectorMark (inspected at commit `728bb92ba662af74e2b76f6f116fb021a43e8e6b`).
- **Official event claim:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2611.10858.json
- **Claim (from the live official claim list):** On 1,000 MS-COCO val images at per-key FPR 1e-6, VectorMark's strict all-colluder TPR under K-user averaging is 1.00 at K=5 and 0.996 at K=10, versus at most 0.945 (K=5) and 0.171 (K=10) for any baseline (SS-DFT), while keeping 0.985 single-key TPR under geometric transforms, where every baseline is at or below 0.491.
- **Paper location:** Table 1, page 6.
- **Reproduction blocker (Dec 3, 2026):** The authors' repository says the code and pretrained models are coming soon. The event card's reference to a released model conflicts with the repository; check for updates or contact the authors. An independent implementation remains possible, but the inspected paper sections leave architecture and training details to clarify. A partial implementation or different result alone would not falsify the claim.
- **Initial note:** Appendix C reports ~280 seconds for the main evaluation grid and ~25 hours on one H200 for training; these are author-reported costs, not estimates for our hardware. Inspect the analytic calibration behind the per-key FPR of 1e-6, reproduce strict all-colluder TPR under identical image/attack draws, and track visual quality alongside detection. Tests of key geometry or calibration alone do not reproduce the image-level claim.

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

## FedAdaVR: Adaptive Variance Reduction for Robust Federated Learning under Limited Client Participation

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 3, arXiv:2601.22204.
- **Authors:** S M Ruhul Kabir Howlader, Xiao Chen, Yifei Xie, Lu Liu.
- **Paper:** https://arxiv.org/abs/2601.22204v3
- **Claim provided by the user:** Quantizing historical client updates reduces their server-side storage payload while retaining competitive CIFAR-10 learning behavior; communication remains FP32.
- **Paper location:** Table 4 estimates server-side storage across model sizes and client populations; Figure 10 compares accuracy and loss for the four precisions on CIFAR-10 with LQ-1 partitioning. The official claim ID remains unconfirmed.
- **Task provided by the user:** Implement and audit the specified storage formats, then reproduce the matched four-precision learning/storage trade-off.
- **Initial note:** FP32, FP16, Int8 and packed Int4 apply to stored historical updates, not client-server communication. The paper reports nominal value-payload reductions of 50%, 75% and 87.5% for FP16, Int8 and Int4 relative to FP32; account for scales, padding and other overhead separately. The CIFAR-10 LQ-1 setup uses 250 clients, five participating per round, 1,500 rounds and the final 150 rounds for average accuracy. Exact implementation and experiment configuration still need verification.

## DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2602.00656.
- **Authors:** Yingxu Wang, Xinwang Liu, Mengzhu Wang, Siyang Gao, Nan Yin.
- **Paper:** https://arxiv.org/abs/2602.00656v2
- **Claim provided by the user:** The reported polar-flow adaptation system improves target classification over its no-flow/radial/angular/polar ablations on the tested Mutagenicity transfers.
- **Paper location:** Table 2 in the current v2 paper reports component ablations on Mutagenicity; Table 1 is the broader cross-domain benchmark. The official claim ID remains unconfirmed.
- **Task provided by the user:** Reproduce the component-ablation improvement with target-label isolation and exact domain provenance.
- **Initial note:** DisRFM is an unsupervised graph domain adaptation method: source labels train the classifier, while target labels must remain isolated from training and model selection. It represents graph embeddings using Riemannian polar coordinates and combines radial alignment, confidence-filtered angular alignment and topology-conditioned flow matching. The tested Mutagenicity partitions (M0-M3), exact graph construction, provenance and ablation protocol need verification before running; the paper reports five independent runs and A100 hardware.

## How Does RL Post-training Induce Skill Composition? A Case Study on Countdown

- **Status:** Option to consider; not yet selected.
- **Paper:** Version 2, arXiv:2512.01775.
- **Authors:** Simon Park, Simran Kaur, Sanjeev Arora.
- **Paper:** https://arxiv.org/abs/2512.01775v2
- **Authors' code:** https://github.com/princeton-pli/RL-skill-comp
- **Claim provided by the user:** Reproduce fixed-length compositional transfer after removing the A/B+C pattern and its entire n=4 derivative family from RL training.
- **Paper location:** The v2 paper describes the result in Figure 3 and Appendix B.2 (full held-out family in Table 8); the user-provided event image labels it Table 7. The official claim ID remains unconfirmed.
- **Task provided by the user:** Reproduce fixed-length compositional transfer after removing the A/B+C pattern and its entire n=4 derivative family from RL training.
- **Initial note:** This tests compositional rather than length generalization by holding Countdown input size fixed while withholding the canonical pattern A/B+C and its four-number extensions from RL training. The paper's setup uses Qwen2.5 models and GRPO; evaluation samples 32 answers per held-out question at temperature 0.6 and analyzes pattern coverage and precision, not just aggregate pass@k. Verify the exact canonicalization, all excluded derivatives, training/evaluation splits, seeds and checkpoints. The exclusion is from RL training, not necessarily pretraining, so do not claim the base model never saw these patterns.

## Fisher Information and the Geometry of Memorization in Neural Networks

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2610.16161 · [Event claim, index position 879](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2610.16161.json)
- **Claim:** Projecting the first convolutional layer of a ResNet-20 onto about 45 leading Fisher directions retains about 78% CIFAR-10 test accuracy (83% before projection), but accuracy on 500 memorized noise images falls to about 23%. The last layer does not show the same separation (Figure 1A–B).

## Compositional Reasoning in Language Models under Reinforcement Learning Post-Training

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2609.19465 · [Event claim, index position 776](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2609.19465.json)
- **Claim:** At test length 10, Qwen3-4B trained on compound tasks reaches about 53% exact match on Level III branch-and-merge tasks, versus about 0% after training on atomic tasks alone. Both reach at least 95% on the corresponding atomic tasks (Figure 3).

## Robustness of Internal Signals for Hallucination Detection in Vision-Language Models

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2610.27041 · [Event claim, index position 914](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2610.27041.json)
- **Claim:** For LLaVA-1.5-13B captions on 5,000 COCO validation images, replacing the image with a blank gray image barely changes the attention-based PAS detector's AUPRC (0.514 to 0.509), while the negative-log-likelihood detector drops from 0.447 to 0.181.

## Diversity Curves for Graph Representation Learning

- **Status:** **Selected (4/5) — Reproduced, Verdict: `verified`**.
- **Paper:** Version 2 (camera-ready NeurIPS 2026, OpenReview `CrzgnsQq7F`), arXiv:2605.06466.
- **Authors:** Katharina Limbeck, Nadja Häusermann, Martin Carrasco, Guy Wolf, Bastian Rieck.
- **Paper:** https://arxiv.org/abs/2605.06466v2 · [Event claim, index position 335](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2605.06466.json) · [Live Spaces claim card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2605.06466.json)
- **Authors' code (pinned):** https://github.com/aidos-lab/diversity_curves @ `636b834ac5a70b923472600153cb5d863e83c512` (`magnipy` @ `006af508f706a1bb1fdbb74c67ce691ea0772f03`).
- **Claim:** On 240 synthetic graphs (10–29 nodes) from four random-graph models (ER, RP, SBM, RG), shortest-path diversity curves achieve a silhouette score of 0.42 ± 0.03 (Table S.1: 0.423 ± 0.034) versus 0.28 ± 0.04 (0.284 ± 0.044) for the strongest baseline, the shortest-path graph kernel (Table 1, p. 7).
- **Local reproduction:** [`repros/2605.06466-diversity-curves/`](./repros/2605.06466-diversity-curves/README.md) (Docker Linux Python 3.10.22, CPU-only). Primary run matched all 8 Table 1 rows to all 3 decimal places (`0.423 ± 0.034` vs `0.284 ± 0.044`), and 10/10 independently regenerated 240-graph datasets passed the official falsification test (`0.462 ± 0.019`, range `0.436`–`0.492`, margin `+0.129` to `+0.165`). Documented a 1-line third-party `toper==1.0.3` bug (`reduce_thresholds` missing `max_len`) and an upstream `make_splits` CV index-leakage bug (affects Accuracy column only; zero effect on Silhouette Score).

## The Labeling Problem in Hallucination Detection Benchmarks: An Empirical Evaluation

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2610.08026 · [Event claim, index position 857](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2610.08026.json)
- **Claim:** Changing the GPT-5-mini judge's criterion from faithfulness to a reference answer to factual correctness improves agreement with human factual-correctness labels across three answer-generating models. The largest gain is for Mistral-7B answers: Cohen's kappa rises from 0.194 to 0.626.

## Learning Options for Compositional Motor Control with Adapter Banks

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2609.17042 · [Event claim, index position 773](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2609.17042.json)
- **Claim:** After 350 steps optimizing how to combine movements in a frozen controller, the adapter-bank student reaches about 0.005 final hand-position L1 error on a novel two-petal trajectory, versus about 0.04 for the rule-input-conditioned teacher.

## Exposing and Mitigating Temporal Attack in Deepfake Video Detection

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2605.07398 · [Event claim, index position 356](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2605.07398.json)
- **Claim:** Across six video test sets and four temporal perturbations, SpinShield improves AUC by an average of 21.30 percentage points over the strongest video-level baseline.

## ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2603.14326 · [Event claim, index position 222](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2603.14326.json)
- **Claim:** On PTB-XL, Qwen3-VL-8B-Instruct completes only 5.80% of reasoning chains under the strict criterion. Its diagnostic accuracy is 53.70% when asked directly and 87.48% when given the ground-truth reasoning history.

## Mapping Uncharted Symmetries: Machine Discovery in Combinatorics

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2605.19063 · [Event claim, index position 490](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2605.19063.json)
- **Claim:** On 2,366 noncrossing partitions with homogeneity fixed at 2, MapSeek-Functional satisfies all prescribed counting constraints in 49/50 runs with no validation split, 18/50 with 5% validation, and 2/50 with 10% validation (Table 1). Satisfying those finite constraints is not a proof of a general formula.

## ITPEval: Benchmarking Formal Translation Across Interactive Theorem Provers

- **Status:** Option to consider; not yet selected.
- **Paper:** https://arxiv.org/abs/2607.19407 · [Event claim, index position 719](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/blob/main/site/p/2607.19407.json)
- **Claim:** On a single zero-shot attempt per directed translation pair, the target prover accepts 57/192 (29.7%) of GPT-5.5's proof translations on the controlled benchmark, compared with 36/696 (5.2%) on the cross-library benchmark.

## Claim-list browsing progress

- Current position reported by the user: page 194/1046.
