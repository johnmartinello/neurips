# NeurIPS 2026 Reproduction Workspace

This workspace supports participation in the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) event. As of Dec 7, 2026 (Org Card v21), the event is live (Nov 30–Dec 13, 2026; submission deadline Dec 13, 23:59 AoE), registration is closed (Nov 29), credits have been emailed to eligible participants, and the official claim list is live with 2,075 papers. The submission form (a Gradio app and MCP server) is scheduled to open Monday, Dec 7, 2026, and requires at least one build-category entry (RL environment, workflow app, explainer, falsification, or open artifact) in addition to a paper reproduction to qualify for any award, plus a human-written main takeaway. No fixed folder layout or starter template is mandated; the submission form provides an automated advisory checklist and flags secrets/PII (keys, tokens, emails, home folders). Full judging criteria, figure/plot rubric, and live leaderboard remain listed as TBD. Check the latest official event page and claim list before treating any format or deadline here as final; official instructions take precedence.

## Checking event rules

- Before event-related work or advice, open the official event page and check its latest linked guide, claim list, and starter template when available. This applies to paper or claim selection, experiment planning, rule interpretation, and preparing or publishing a submission. If the sources cannot be reached, say so and do not present remembered rules or dates as current.
- Compare the current official information with these instructions. If a detail previously marked TBD is announced, or a rule or deadline changes, tell the user what changed and cite the official source. Recommend the specific update needed in this file; do not silently change competition rules or deadlines here.

## Reproduction standards

- Define the claim before experimenting. Record the paper title and version, authors, link, claim ID if available, exact page/table/figure/equation, paper-reported value, metric, dataset and split, model, and evaluation protocol. Prefer a claim from the official claim list when available.
- Write down the intended reproduction protocol before running: entry point, data and preprocessing, checkpoint, evaluation procedure, expected outputs, and any known deviations. Mark missing details as unknown and investigate them; do not silently guess or present an implementation choice as a paper requirement.
- If required code, checkpoints, data, or configuration are unavailable, record the blocker and its effect on the claim. Do not silently substitute them; document and justify any alternative as a deviation, and use `inconclusive` when the remaining evidence cannot support a verdict.
- Prefer the authors' official code, checkpoint, and data. Record the source revision or artifact identifier. Distinguish paper instructions from implementation choices. Do not silently change upstream code; keep necessary local patches small and document what changed and why.
- Estimate compute, storage, and network needs before starting. For stochastic experiments, use the paper's seed/repetition procedure when stated; otherwise justify the number of runs and report every run, not only the best one.
- Start with a smoke test, then run the planned experiment. A smoke test or partial run is useful for debugging, but is not evidence that the claim was reproduced.
- Use focused automated tests where practical to check the implementation and metric calculations independently of experiment results. Passing tests do not by themselves establish that the paper's claim was reproduced.
- Make experiments repeatable. Record the exact command, configuration, code revision, seed(s), software versions, relevant hardware, runtime, data/checkpoint identifiers, and any deviations from the paper. Pin dependencies with the repository's existing mechanism; use a lockfile or container when appropriate.
- Preserve complete run output, including failed runs. Do not overwrite or selectively omit runs when reporting results. Keep large artifacts out of version control when appropriate, but provide stable public links or clear retrieval instructions.
- Compare the reproduced and reported values using the paper's stated tolerance or evaluation procedure. If none is specified, explain the comparison criterion and its limitations rather than inventing an authoritative threshold.

## Verdicts and reporting

- Use only the event's verdicts: `verified`, `falsified`, or `inconclusive`.
- Use `verified` only when the stated protocol was followed and the observed result agrees under a justified comparison criterion. Describe meaningful variance and any reduced scale.
- Use `falsified` only when a valid, sufficiently controlled experiment provides evidence against the claim. Include the runnable evidence and distinguish a problem in the paper's claim from a bug, environment mismatch, or reproduction error.
- Use `inconclusive` when evidence is insufficient, the run is incomplete, compute/data access is limiting, or confounders prevent a sound conclusion. State what remains unresolved.
- Report both the paper's number and the observed number, with units and metric definitions. Be explicit about deviations, failed attempts, uncertainty, and limitations; do not imply full-scale reproduction when using fewer steps, less data, or different hardware.

## Submission and workspace hygiene

- Follow the current official requirement of one public Hugging Face Space per paper unless the rules change. The published checklist calls for a runnable experiment script, exact environment, paper and observed results, full run logs, verdict, and agent trace (published to a public Hub dataset), plus at least one build-category entry (RL environment, workflow app, explainer, falsification, or open artifact) and a human-written main takeaway in the submission form. Make each item easy to locate; the submission form checks your Space automatically and shows an advisory checklist while judges inspect the Space directly.
- Keep each paper's protocol, configurations, results, and run logs separate and clearly identified. Treat any local organization as provisional, not as an official layout.
- Keep the agent conversation trace separate from experiment stdout/stderr logs. For VS Code Copilot, open the session in the Chat view, run `Chat: Export Chat...` from the Command Palette, and save the JSON transcript. VS Code also offers `Copy All` from the chat context menu to copy the conversation as Markdown. Review the export before sharing; do not assume a VS Code export by itself meets the event's Hub dataset format or publishing requirements. Use the event's official publishing method when available. For other agents, use their native export and follow the same review and format checks.
- Keep credentials, access tokens, private data, and personal information out of source, logs, notebooks, and agent traces. Inspect public artifacts before publishing (the submission form flags keys, tokens, email addresses, and home folders); do not publish data or model files unless their licenses and terms permit it.
- Track the per-participant limit of five papers. Currently 4 of 5 slots are selected: `2605.06466` (Diversity Curves for Graph Representation Learning — reproduced, `verified`), `2603.05228` (The Geometric Inductive Bias of Grokking), `2602.08616` (Breaking the Grid), and `2602.13483` (Finding Interpretable Prompt-Specific Circuits in Language Models / ACC++). One slot remains open; ask before filling the fifth slot or swapping an existing paper.
- Preserve existing user work. Avoid destructive cleanup, expensive training, or large downloads without first explaining the cost or risk. Prefer focused scripts and documented commands over opaque notebook-only workflows.
- When making code changes, add or update focused tests where practical and run the narrowest relevant check. Do not present unrun commands or tests as successful.

## Working with AI agents

- Use the Hugging Face `hf` CLI and the repository's generated `hf-cli` Skill in `.agents/skills/hf-cli/` for Hub workflows. Install the CLI using the [official instructions](https://huggingface.co/docs/hub/agents-cli), then run `hf skills add` from the repository root to create or refresh the project skill (`hf skills add --force` overwrites it).
- Keep Hub tokens out of source, logs, notebooks, and traces.
- Separate facts from hypotheses. Cite the source file, paper passage, command output, or run log behind substantive conclusions.
- Ask for confirmation before spending substantial compute, using paid services, uploading artifacts, or publishing anything. Never expose secrets in prompts, traces, or generated files.
- Record the agent and model actually used, the extent of human assistance, and whether other reproductions were consulted, as requested by the event page. Keep agent contributions and human changes transparent; do not fabricate traces or claim that an agent performed work it did not perform.`a