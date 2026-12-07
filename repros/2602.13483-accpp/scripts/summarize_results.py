"""Aggregate Modal reproduction outputs into Table 1, Figure 23, plots, and verdict.

Reads `results/modal_raw_summary.json` (exported from the Modal Volume) and
`configs/experiments.json`, then produces:
  - results/table1_reproduced.{csv,json,md}
  - results/fig23_reproduced.{csv,json,md}
  - results/verdict_summary.json
  - results/figures/table1_nodes_edges_comparison.{png,pdf}
  - results/figures/fig23_circuit_comparison.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from metrics import compare_table1_setting, evaluate_claim_verdict


def _fmt_mean_se(mean: float | None, se: float | None) -> str:
    if mean is None or se is None:
        return "—"
    return f"{mean:.1f} ± {se:.1f}"


def _fmt_ratio(r: float | None) -> str:
    if r is None:
        return "—"
    return f"{r:.2f}×"


def _fmt_float(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def build_table1_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Task | Model | $N_{\\text{traced}}$ (ACC / ACC++ / Exp.) | Paper ACC Nodes | Obs ACC Nodes | Paper ACC++ Nodes | Obs ACC++ Nodes | Node Ratio (Paper / Obs) | Paper ACC Edges | Obs ACC Edges | Paper ACC++ Edges | Obs ACC++ Edges | Edge Ratio (Paper / Obs) |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        n_col = f"{r['acc_n_traced']} / {r['accpp_n_traced']} / {r['expected_n_traced']}"
        p_an = f"{r['paper_acc_nodes']} ± {r['paper_acc_nodes_se']}"
        p_pn = f"{r['paper_accpp_nodes']} ± {r['paper_accpp_nodes_se']}"
        p_ae = f"{r['paper_acc_edges']} ± {r['paper_acc_edges_se']}"
        p_pe = f"{r['paper_accpp_edges']} ± {r['paper_accpp_edges_se']}"
        nr = f"{_fmt_ratio(r['paper_node_ratio'])} / {_fmt_ratio(r['obs_node_ratio'])}"
        er = f"{_fmt_ratio(r['paper_edge_ratio'])} / {_fmt_ratio(r['obs_edge_ratio'])}"
        lines.append(
            f"| {r['task'].upper()} | `{r['model']}` | {n_col} | {p_an} | "
            f"{_fmt_mean_se(r['obs_acc_nodes'], r['obs_acc_nodes_se'])} | {p_pn} | "
            f"{_fmt_mean_se(r['obs_accpp_nodes'], r['obs_accpp_nodes_se'])} | {nr} | "
            f"{p_ae} | {_fmt_mean_se(r['obs_acc_edges'], r['obs_acc_edges_se'])} | {p_pe} | "
            f"{_fmt_mean_se(r['obs_accpp_edges'], r['obs_accpp_edges_se'])} | {er} |"
        )
    return "\n".join(lines) + "\n"


def build_fig23_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Setting | Canonical Reference | ACC Paper (P / R / F1) | ACC Obs (P / R / F1) | ACC++ Paper (P / R / F1) | ACC++ Obs (P / R / F1) | Thresholds Used (ACC / ACC++) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        p_acc = f"{r['paper_acc_p']:.4f} / {r['paper_acc_r']:.4f} / {r['paper_acc_f1']:.4f}"
        o_acc = (
            f"{r['obs_acc_p']:.4f} / {r['obs_acc_r']:.4f} / {r['obs_acc_f1']:.4f}"
            if r["obs_acc_f1"] is not None else "—"
        )
        p_pp = f"{r['paper_accpp_p']:.4f} / {r['paper_accpp_r']:.4f} / {r['paper_accpp_f1']:.4f}"
        o_pp = (
            f"{r['obs_accpp_p']:.4f} / {r['obs_accpp_r']:.4f} / {r['obs_accpp_f1']:.4f}"
            if r["obs_accpp_f1"] is not None else "—"
        )
        ths = f"{r.get('acc_th', '—')} / {r.get('accpp_th', '—')}"
        lines.append(
            f"| `{r['model']}` / {r['task'].upper()} | {r['canonical_baseline']} | {p_acc} | {o_acc} | {p_pp} | {o_pp} | {ths} |"
        )
    return "\n".join(lines) + "\n"


def plot_table1_comparison(rows: list[dict[str, Any]], out_dir: Path) -> None:
    completed = [r for r in rows if r["complete"]]
    if not completed:
        return

    labels = [f"{r['task'].upper()}\n{r['model']}" for r in completed]
    x = np.arange(len(completed))
    w = 0.2

    fig, axes = plt.subplots(2, 1, figsize=(max(9, 1.4 * len(completed)), 7.5), sharex=True)
    for ax, metric, title in [
        (axes[0], "nodes", "Mean Nodes per Circuit (log scale, ± SE)"),
        (axes[1], "edges", "Mean Edges per Circuit (log scale, ± SE)"),
    ]:
        p_acc = [r[f"paper_acc_{metric}"] for r in completed]
        p_acc_se = [r[f"paper_acc_{metric}_se"] for r in completed]
        o_acc = [r[f"obs_acc_{metric}"] for r in completed]
        o_acc_se = [r[f"obs_acc_{metric}_se"] for r in completed]
        p_pp = [r[f"paper_accpp_{metric}"] for r in completed]
        p_pp_se = [r[f"paper_accpp_{metric}_se"] for r in completed]
        o_pp = [r[f"obs_accpp_{metric}"] for r in completed]
        o_pp_se = [r[f"obs_accpp_{metric}_se"] for r in completed]

        ax.bar(x - 1.5 * w, p_acc, w, yerr=p_acc_se, capsize=2, label="ACC (Paper)", color="#aec7e8")
        ax.bar(x - 0.5 * w, o_acc, w, yerr=o_acc_se, capsize=2, label="ACC (Observed)", color="#1f77b4")
        ax.bar(x + 0.5 * w, p_pp, w, yerr=p_pp_se, capsize=2, label="ACC++ (Paper)", color="#ffbb78")
        ax.bar(x + 1.5 * w, o_pp, w, yerr=o_pp_se, capsize=2, label="ACC++ (Observed)", color="#ff7f0e")
        ax.set_yscale("log")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if metric == "nodes":
            ax.legend(ncol=4, loc="upper right", fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    fig.suptitle("Table 1 Reproduction: ACC vs. ACC++ Circuit Sizes", fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"table1_nodes_edges_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig23_comparison(rows: list[dict[str, Any]], out_dir: Path) -> None:
    completed = [r for r in rows if r["obs_accpp_f1"] is not None or r["obs_acc_f1"] is not None]
    if not completed:
        return

    fig, axes = plt.subplots(1, len(completed), figsize=(3.6 * len(completed), 3.4), sharey=True)
    if len(completed) == 1:
        axes = [axes]

    metrics = ["Precision", "Recall", "F1"]
    x = np.arange(len(metrics))
    w = 0.2

    for ax, r in zip(axes, completed):
        p_acc = [r["paper_acc_p"], r["paper_acc_r"], r["paper_acc_f1"]]
        p_pp = [r["paper_accpp_p"], r["paper_accpp_r"], r["paper_accpp_f1"]]
        o_acc = (
            [r["obs_acc_p"], r["obs_acc_r"], r["obs_acc_f1"]]
            if r["obs_acc_f1"] is not None else [0.0, 0.0, 0.0]
        )
        o_pp = (
            [r["obs_accpp_p"], r["obs_accpp_r"], r["obs_accpp_f1"]]
            if r["obs_accpp_f1"] is not None else [0.0, 0.0, 0.0]
        )
        ax.bar(x - 1.5 * w, p_acc, w, label="ACC (Paper)", color="#aec7e8")
        ax.bar(x - 0.5 * w, o_acc, w, label="ACC (Obs)", color="#1f77b4")
        ax.bar(x + 0.5 * w, p_pp, w, label="ACC++ (Paper)", color="#ffbb78")
        ax.bar(x + 1.5 * w, o_pp, w, label="ACC++ (Obs)", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(f"{r['model']} / {r['task'].upper()}\n(ref: {r['canonical_baseline']})", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8)
    fig.suptitle("Figure 23 Reproduction: Reference-Circuit Precision / Recall / F1", fontsize=11, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig23_circuit_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize(raw_summary_path: Path, config_path: Path, results_dir: Path) -> dict[str, Any]:
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    with open(raw_summary_path, encoding="utf-8") as f:
        raw = json.load(f)

    graph_stats = raw.get("graph_stats", {})
    fig23_raw = raw.get("fig23", {})

    table1_rows: list[dict[str, Any]] = []
    fig23_rows: list[dict[str, Any]] = []

    for s in cfg["table1_settings"]:
        sid = s["id"]
        acc_s = graph_stats.get("acc", {}).get(sid)
        accpp_s = graph_stats.get("accpp", {}).get(sid)
        table1_rows.append(compare_table1_setting(s, acc_s, accpp_s))

        if s.get("has_fig23"):
            pf = s["paper_fig23"]
            obs_acc = fig23_raw.get("acc", {}).get(sid, {})
            obs_pp = fig23_raw.get("accpp", {}).get(sid, {})
            fig23_rows.append({
                "id": sid,
                "model": s["model_short"],
                "task": s["task"],
                "canonical_baseline": s["canonical_baseline"],
                "paper_acc_p": pf["acc"]["precision"],
                "paper_acc_r": pf["acc"]["recall"],
                "paper_acc_f1": pf["acc"]["f1"],
                "obs_acc_p": obs_acc.get("precision"),
                "obs_acc_r": obs_acc.get("recall"),
                "obs_acc_f1": obs_acc.get("f1"),
                "acc_th": obs_acc.get("threshold"),
                "paper_accpp_p": pf["accpp"]["precision"],
                "paper_accpp_r": pf["accpp"]["recall"],
                "paper_accpp_f1": pf["accpp"]["f1"],
                "obs_accpp_p": obs_pp.get("precision"),
                "obs_accpp_r": obs_pp.get("recall"),
                "obs_accpp_f1": obs_pp.get("f1"),
                "accpp_th": obs_pp.get("threshold"),
                "accpp_all_thresholds": obs_pp.get("all_thresholds", {}),
                "acc_all_thresholds": obs_acc.get("all_thresholds", {}),
            })

    verdict = evaluate_claim_verdict(table1_rows, fig23_rows)

    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(table1_rows).to_csv(results_dir / "table1_reproduced.csv", index=False)
    with open(results_dir / "table1_reproduced.json", "w", encoding="utf-8") as f:
        json.dump(table1_rows, f, indent=2)
    with open(results_dir / "table1_reproduced.md", "w", encoding="utf-8") as f:
        f.write(build_table1_markdown(table1_rows))

    pd.DataFrame(
        [{k: v for k, v in r.items() if not k.endswith("_all_thresholds")} for r in fig23_rows]
    ).to_csv(results_dir / "fig23_reproduced.csv", index=False)
    with open(results_dir / "fig23_reproduced.json", "w", encoding="utf-8") as f:
        json.dump(fig23_rows, f, indent=2)
    with open(results_dir / "fig23_reproduced.md", "w", encoding="utf-8") as f:
        f.write(build_fig23_markdown(fig23_rows))

    with open(results_dir / "verdict_summary.json", "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)

    plot_table1_comparison(table1_rows, fig_dir)
    plot_fig23_comparison(fig23_rows, fig_dir)

    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ACC++ reproduction results")
    parser.add_argument(
        "--raw",
        type=Path,
        default=REPRO_ROOT / "results" / "modal_raw_summary.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPRO_ROOT / "configs" / "experiments.json",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=REPRO_ROOT / "results",
    )
    args = parser.parse_args()
    verdict = summarize(args.raw, args.config, args.out_dir)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
