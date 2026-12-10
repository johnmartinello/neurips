"""Render index.html (the static Space landing page) from results.json, results/verdict_summary.json and the figures.

    python scripts/build_space.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_DIR, WORKSPACE, atomic_write_text, log, read_json  # noqa: E402

FIGS = [("figure2_comparison.png", "Figure 2 (seed 2): the paper's panels, our run of the authors' code on the same 1,000-epoch grid, and our 5-epoch aligned curves"),
        ("table3_peaks.png", "Table 3: per-seed peak test accuracy, seeds 1–10 and 11–40"),
        ("uniform_vs_learned.png", "Matched control: the same models with learned attention"),
        ("onset_vs_train99.png", "When does test accuracy start rising, relative to memorising the training set?"),
        ("heads_factorial.png", "λ=1 failures: output head × weight decay"),
        ("extended_success.png", "Success rates with 95% intervals"),
        ("uniform_curves_all_seeds.png", "All uniform-attention curves (5-epoch grid)"),
        ("ln_learned_100k.png", "LayerNorm with learned attention, extended to 100k epochs")]


def main() -> int:
    res = read_json(WORKSPACE / "results.json")
    ver = read_json(RESULTS_DIR / "verdict_summary.json")
    rows = []
    for cid, rep in res["reported"].items():
        m = res["measured"][cid]
        mp = "–" if m["mean_peak_pct"] is None else f"{m['mean_peak_pct']:.2f}%"
        ci = "" if not m.get("bootstrap_ci95_pct") else f" [{m['bootstrap_ci95_pct'][0]:.2f}, {m['bootstrap_ci95_pct'][1]:.2f}]"
        ext = m.get("extended_seeds_11_40") or {}
        rows.append(f"<tr><td>{html.escape(rep['label'])}</td><td>{rep['mean_peak_pct']:.2f}%</td><td>{rep['success_100']}</td>"
                    f"<td>{mp}{ci}</td><td>{m['success_100']}</td><td>{'yes' if m.get('consistent_C1') else 'no'}</td>"
                    f"<td>{(str(ext.get('success')) + '/' + str(ext.get('n'))) if ext.get('n') else '–'}</td></tr>")
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in res["verdict_reasons"])
    crit = res["criteria"]
    figs = "".join(f'<figure><img src="results/figures/{f}" alt="{html.escape(c)}" loading="lazy"><figcaption>{html.escape(c)}</figcaption></figure>'
                   for f, c in FIGS if (RESULTS_DIR / "figures" / f).exists())
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reproduction: The Geometric Inductive Bias of Grokking (arXiv:2603.05228), Table 3</title>
<style>
body{{font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1100px;margin:0 auto;padding:18px;color:#1d1d1f;background:#fbfaf7}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin-top:26px}} table{{border-collapse:collapse;width:100%;font-size:14px;background:#fff}}
td,th{{border:1px solid #e4e1da;padding:5px 8px;text-align:left}} th{{background:#f4f2ec}} .verdict{{display:inline-block;padding:3px 12px;border-radius:999px;background:#1d1d1f;color:#fff;font-weight:600}}
figure{{margin:16px 0;background:#fff;border:1px solid #e4e1da;border-radius:8px;padding:8px}} figure img{{width:100%;height:auto}} figcaption{{font-size:13px;color:#6b6b70}}
code{{background:#f1efe9;padding:0 3px;border-radius:3px}} a{{color:#3a6b4c}}
</style></head><body>
<h1>Reproduction: <em>The Geometric Inductive Bias of Grokking</em> — Table 3 (Uniform Attention Ablation)</h1>
<p><a href="https://arxiv.org/abs/2603.05228v3">arXiv:2603.05228v3</a> · <a href="{html.escape(res['paper']['claim_card'])}">official claim card</a> ·
NeurIPS 2026 ML Intern Reproductions. Full details: <code>README.md</code>, <code>PROTOCOL.md</code>, <code>results/summary_report.md</code>.</p>
<p>Verdict: <span class="verdict">{html.escape(res['verdict'])}</span></p><ul>{reasons}</ul>
<h2>Table 3: paper vs. reproduction</h2>
<p>{html.escape(res['metric'])}. Our numbers come from running the authors' unmodified notebook code (seeds 1–10).</p>
<table><tr><th>Row (paper label)</th><th>Paper mean peak</th><th>Paper seeds at 100%</th><th>Ours mean peak [95% CI]</th><th>Ours seeds at 100%</th><th>C1 consistent</th><th>Ours, seeds 11–40</th></tr>
{''.join(rows)}</table>
<h2>Additional pre-registered checks</h2>
<ul><li>Uniform attention reached 99% test accuracy earlier than the same model with learned attention (C4): {html.escape(json.dumps(crit['C4_uniform_earlier_than_learned']))}</li>
<li>Test accuracy started rising before training accuracy reached 99% (C5): {html.escape(json.dumps(crit['C5_onset_before_train99']))}</li>
<li>Which output head explains the λ=1 failures (C3): <code>{html.escape(str(crit['C3_head_attribution']))}</code></li></ul>
<h2>Figures</h2>{figs}
<h2>Reproduce</h2>
<pre><code>docker build -f env/Dockerfile -t grokking-repro:2603.05228 .
python scripts/run_all.py --profile full</code></pre>
<p>Hardware: {html.escape(res['hardware'])}. Training time (sum of runs): {res['runtime_min']} min.</p>
</body></html>
"""
    atomic_write_text(WORKSPACE / "index.html", page)
    log(f"wrote index.html (verdict {res['verdict']}, {len(rows)} rows, {figs.count('<figure>')} figures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
