# Publishing checklist — arXiv:2603.05228 reproduction

**Nothing has been uploaded, published or submitted.** The four Hub repositories below do not exist yet. Every command here is for the author to run after reviewing the outputs. This file is excluded from the Space upload.

| What | Local folder | Planned Hub repository |
|---|---|---|
| Reproduction Space (static) | staged into `dist/space/` by `scripts/precheck_space.py --stage` | `johnlmao/neurips26-repro-2603-05228` |
| Explainer Space (build entry) | `explainer/` | `johnlmao/neurips26-explainer-2603-05228` |
| Open artifact dataset (build entry) | `open_artifact/` | `johnlmao/neurips26-grokking-curves-2603-05228` |
| Agent trace dataset | `traces/` | `johnlmao/neurips26-trace-2603-05228` |

All commands run from this folder (`repros/2603.05228-geometric-grokking`) in PowerShell.

## 1. Write the human parts (required by the event)

- [ ] **Main takeaway** for the submission form. The event disqualifies takeaways that were clearly written by an agent.
- [ ] **"Why I chose this concept"** in `explainer/README.md`. Replace the `TODO(user)` comment.
- [ ] Confirm that no placeholder is left. This command should print nothing:

  ```powershell
  Select-String -Path README.md, explainer\README.md, open_artifact\README.md, traces\README.md -Pattern "TODO\(user\)"
  ```

## 2. Review

- [ ] Read `results/summary_report.md` and the verdict section of `README.md`. Check that the caveats are the ones you want to stand behind.
- [ ] Open the explainer locally and click through it (`python -m http.server 8000` inside `explainer/`, then open http://localhost:8000).
- [ ] **Trace decisions.**
  - The trace keeps every message, tool call and output, minus the parts listed in `traces/README.md`.
  - It contains the contents of repository files the agent read, including `.github/copilot-instructions.md`. That file is already public in the GitHub repository.
  - Decide which extra identifiers to redact with `--term`: employer or team names, internal project names, work account handles, and your GitHub username if you do not want it in the trace. Never write these terms into a file; pass them on the command line only.
  - Tool outputs that displayed the authors' (unlicensed) repository files are replaced by a link to the pinned commit. The agent's own messages may still mention short identifiers from that code (function and variable names). Decide whether that is acceptable.

## 3. Re-export & scrub the trace (right before uploading)

Work spanned two Copilot sessions: the primary research/build/training session (`770194b2-...`, Claude Opus 5.5) and the post-run verification/analysis/packaging session (`5c8d9c99-...`, Gemini 4 Neon). `traces/chat.json` and `traces/chat_1.json` (VS Code `Chat: Export Chat...` exports) are already scrubbed (`scrub_report_chat.json`, `scrub_report_chat_1.json`, `0` PII findings). If you re-export `chat_1.json` after finishing this chat, scrub it again with `scripts/scrub_trace.py`:

```powershell
$repo = (Resolve-Path ..\..).Path
$sess2 = "$env:USERPROFILE\.copilot\session-state\5c8d9c99-e795-4be2-aa94-e430979627e0"
python scripts\scrub_trace.py --in traces\chat_1.json --out traces\chat_1.clean.tmp --report traces\scrub_report_chat_1.json `
  --workspace $repo --session-dir $sess2 --term "<private term 1>" --term "<private term 2>"
if ($LASTEXITCODE -eq 0) { Move-Item -Force traces\chat_1.clean.tmp traces\chat_1.json }
```

Optionally, you can also export the native Copilot SDK `events.jsonl` streams for both sessions:

```powershell
$repo = (Resolve-Path ..\..).Path

# Part 1: primary session (research, protocol, Docker env, code, tests, all 249 training runs)
$sess1 = "$env:USERPROFILE\.copilot\session-state\770194b2-0e4e-41cb-b775-46e63544a8d8"
python scripts\scrub_trace.py --in "$sess1\events.jsonl" --out traces\session.jsonl --report traces\scrub_report.json `
  --workspace $repo --session-dir $sess1 --public-file "$repo\.github\copilot-instructions.md" `
  --term "<private term 1>" --term "<private term 2>"

# Part 2: continuation session (run verification, analysis, README finalization, explainer screenshots, packaging, P0 test rerun)
$sess2 = "$env:USERPROFILE\.copilot\session-state\5c8d9c99-e795-4be2-aa94-e430979627e0"
python scripts\scrub_trace.py --in "$sess2\events.jsonl" --out traces\session_part2.jsonl --report traces\scrub_report_part2.json `
  --workspace $repo --session-dir $sess2 --public-file "$repo\.github\copilot-instructions.md" `
  --term "<private term 1>" --term "<private term 2>"
```

Each command exits with code 1 and `"clean": false` if anything that should have been removed is still present. Do not upload in that case. The script redacts the local account name automatically.

## 4. Final local checks

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace grokking-repro:2603.05228 python -m pytest -q -p no:cacheprovider
node explainer\test_explainer.mjs
python scripts\scrub_pii.py --term "<private term 1>" --term "<private term 2>"
python scripts\scrub_pii.py --root explainer
python scripts\scrub_pii.py --root open_artifact
python scripts\scrub_pii.py --root traces
if (Test-Path dist\space) { Remove-Item dist\space -Recurse -Force }
python scripts\precheck_space.py --stage dist\space
```

Every check must pass. `precheck_space.py` mirrors the submission form's automated checks and, when they all pass, copies exactly the checked files into `dist\space`.

## 5. Upload (only after you approve)

```powershell
hf auth whoami   # should show your publishing account

hf repos create johnlmao/neurips26-repro-2603-05228 --type space --sdk static --public --exist-ok
hf upload johnlmao/neurips26-repro-2603-05228 dist\space . --type space --commit-message "Reproduction of arXiv:2603.05228 Table 3"

hf repos create johnlmao/neurips26-explainer-2603-05228 --type space --sdk static --public --exist-ok
hf upload johnlmao/neurips26-explainer-2603-05228 explainer . --type space --commit-message "Explainer for arXiv:2603.05228 Table 3"

hf repos create johnlmao/neurips26-grokking-curves-2603-05228 --type dataset --public --exist-ok
hf upload johnlmao/neurips26-grokking-curves-2603-05228 open_artifact . --type dataset --commit-message "Training curves and weights (arXiv:2603.05228 reproduction)"

hf repos create johnlmao/neurips26-trace-2603-05228 --type dataset --public --exist-ok
Get-ChildItem traces -Force | Select-Object Name   # must list only scrubbed trace files, scrub_report_*.json, and README.md
hf upload johnlmao/neurips26-trace-2603-05228 traces . --type dataset --commit-message "Agent trace"
```

After uploading:

- [ ] Open each Space and check that it builds and renders, including the figures and the explainer's charts.
- [ ] Open each dataset page and check that the viewer shows the `per_run`, `curves_dense` and `curves_faithful` configurations.
- [ ] Update the root `README.md` row for this paper and `papers-to-consider.md` with the live links.

## 6. Submission form

Use the official form linked from the [event page](https://huggingface.co/Neurips-2026-MLIntern-Repro). Its automated checklist is advisory; judges inspect the Space directly.

- **Paper / claim:** arXiv:2603.05228, Table 3 (Uniform Attention Ablation), claim card `2603.05228.json`.
- **Space:** `johnlmao/neurips26-repro-2603-05228`.
- **Verdict:** `verified` (stated at the top of `README.md` and in `results.json` → `verdict`).
- **Ran on Modal:** no (local Docker with an NVIDIA RTX 1000 Ada laptop GPU).
- **Build categories:** open artifact (`johnlmao/neurips26-grokking-curves-2603-05228`) and explainer (`johnlmao/neurips26-explainer-2603-05228`).
- **Agent trace:** `johnlmao/neurips26-trace-2603-05228`.
- **Agent and models:** VS Code Copilot agent (Copilot SDK) across two sessions — Claude Opus 5.5 for research, protocol, Docker environment, code, tests, and all 249 training runs; Gemini 4 Neon for post-run verification, `analyze.py`/`plots.py`/`app.mjs` polish, README finalization, explainer screenshots, packaging, and final P0 test rerun. Describe your own involvement: choosing the paper, the planning decisions, reviews, and the parts you wrote.
- **Other reproductions consulted:** none.
- **Main takeaway:** your own words (step 1).
- **Deadline:** Dec 13, 2026, 23:59 AoE (Dec 14, 11:59 UTC). Check the event page for changes.
