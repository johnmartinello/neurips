# Reproduction: ACC++ — *Finding Interpretable Prompt-Specific Circuits in Language Models* (`arXiv:2602.13483`)

**Event:** [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro)  
**Verdict:** `pending` (protocol registered, unit tests ready, awaiting Modal execution)  
**Execution Platform:** Modal (Linux Python 3.10.17, L4 / A100-80GB GPU + high-RAM CPU containers, `NVIDIA_TF32_OVERRIDE=0`)

## Official Claim
- **Claim Card:** [`2602.13483.json`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.13483.json)
- **Paper:** [arXiv:2602.13483v3](https://arxiv.org/abs/2602.13483v3) (camera-ready NeurIPS 2026; claim card references [v2](https://arxiv.org/abs/2602.13483v2) — Table 1 verified identical).
- **Target:** Table 1 (p. 5, all 8 task/model settings for ACC vs. ACC++ mean ± SE nodes and edges) and Appendix E Figure 23 (reference-circuit Precision / Recall / F1 across GPT-2 Small IOI/GP/GT and Pythia-160M IOI).
- **Official Code (pinned):**
  - ACC++: [`gaabrielfranco/finding-interpretable-circuits`](https://github.com/gaabrielfranco/finding-interpretable-circuits) @ `f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559`
  - ACC (NeurIPS 2025 baseline): [`gaabrielfranco/pinpointing-attention-causal-communication`](https://github.com/gaabrielfranco/pinpointing-attention-causal-communication) @ `2a33ff5a878d03cec5efa4986f9db706d397091b`

See [PROTOCOL.md](./PROTOCOL.md) for the full pre-registered experimental protocol, hardware/environment specification, and documented upstream workarounds.

## Quickstart

### 1. Local controller setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r env\requirements-control.txt
.\.venv\Scripts\pytest.exe tests\
```

### 2. Modal authentication & HF gated-model secret (one-time)
```powershell
.\.venv\Scripts\modal.exe setup
# Create Modal secret for gated google/gemma-2-2b (do NOT commit or log the token):
.\.venv\Scripts\modal.exe secret create huggingface-secret HF_TOKEN=$env:HF_TOKEN
```

### 3. Run profiles end-to-end
```powershell
# 1. Smoke test (GPT-2 Small IOI, n=8, ACC + ACC++)
.\.venv\Scripts\python.exe scripts\run_all.py --profile smoke

# 2. Official partial profile (GPT-2 Small IOI, n=256 + Figure 23 P/R/F1)
.\.venv\Scripts\python.exe scripts\run_all.py --profile partial

# 3. Remaining non-Gemma settings (6/8 Table 1 + 4/4 Figure 23)
.\.venv\Scripts\python.exe scripts\run_all.py --profile non_gemma

# 4. Gemma-2 2B IOI + GP (completes 8/8 Table 1)
.\.venv\Scripts\python.exe scripts\run_all.py --profile gemma

# Or run all 8 settings + 4 Figure 23 comparisons in one command:
.\.venv\Scripts\python.exe scripts\run_all.py --profile full
```

## Directory Layout (Provisional)
- `PROTOCOL.md` — Pre-registered claim, targets, pinned revisions, deviations, and comparison criteria
- `configs/experiments.json` — Structured 8-setting + 4-Figure-23 specification and run profiles
- `env/` — Pinned dependency files (`requirements-accpp.txt`, `requirements-acc.txt`, `requirements-control.txt`) and captured remote `hardware_manifest.json`
- `scripts/` — Single entrypoint (`run_all.py`), Modal runner (`run_modal.py`), pure-Python metric engine (`metrics.py`), summarizer/plotter (`summarize_results.py`), and PII scanner (`scrub_pii.py`)
- `tests/` — Focused automated unit tests
- `logs/` — Immutable local + synced remote stdout/stderr logs and `runs_manifest.jsonl`
- `results/` — Reproduced Table 1 & Figure 23 CSV/JSON/Markdown tables, figures, and `verdict_summary.json`
- `traces/` — Separate folder for PII-scrubbed AI agent conversation trace export
