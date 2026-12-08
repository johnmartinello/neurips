"""Aggregate primary Table 1 / Table S.1 outputs, sensitivity runs, and CV diagnostics.

Generates:
- results/table1_comparison.csv
- results/tableS1_comparison.csv
- results/verdict_summary.json
- results/summary_report.md
- results/figures/table1_silhouette_comparison.png
- results/figures/multiseed_robustness.png
- results/figures/pca_diversity_curves.png
- results/figures/make_splits_leakage_diagnostic.png
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.metrics import compare_value, evaluate_claim_falsification

WORKSPACE = Path(__file__).resolve().parent.parent


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def build_table1_and_tableS1(cfg: dict, res_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    t1_rows = []
    for item in cfg["table1_methods"]:
        key = item["key"]
        p_s1 = cfg["tableS1_paper"][key]
        obs = res_df.loc[key] if key in res_df.index else None

        obs_acc_m = _safe_float(obs["acc_mean"]) if obs is not None and "acc_mean" in obs else None
        obs_acc_s = _safe_float(obs["acc_std"]) if obs is not None and "acc_std" in obs else None
        obs_silh_m = _safe_float(obs["silh_mean"]) if obs is not None and "silh_mean" in obs else None
        obs_silh_s = _safe_float(obs["silh_std"]) if obs is not None and "silh_std" in obs else None

        acc_cmp = compare_value(obs_acc_m, obs_acc_s, p_s1["acc_mean"], p_s1["acc_std"])
        silh_cmp = compare_value(obs_silh_m, obs_silh_s, p_s1["silh_mean"], p_s1["silh_std"])

        t1_rows.append({
            "method_key": key,
            "method": item["display_name"],
            "group": item["group"],
            "paper_table1_acc_mean": item["table1_acc_mean"],
            "paper_table1_acc_std": item["table1_acc_std"],
            "paper_tableS1_acc_mean": p_s1["acc_mean"],
            "paper_tableS1_acc_std": p_s1["acc_std"],
            "obs_acc_mean": obs_acc_m,
            "obs_acc_std": obs_acc_s,
            "acc_abs_diff": acc_cmp["abs_diff"],
            "acc_z_diff": acc_cmp["z_diff"],
            "paper_table1_silh_mean": item["table1_silh_mean"],
            "paper_table1_silh_std": item["table1_silh_std"],
            "paper_tableS1_silh_mean": p_s1["silh_mean"],
            "paper_tableS1_silh_std": p_s1["silh_std"],
            "obs_silh_mean": obs_silh_m,
            "obs_silh_std": obs_silh_s,
            "silh_abs_diff": silh_cmp["abs_diff"],
            "silh_z_diff": silh_cmp["z_diff"],
        })

    s1_rows = []
    for key, p in cfg["tableS1_paper"].items():
        obs = res_df.loc[key] if key in res_df.index else None
        row: dict[str, Any] = {
            "method_key": key,
            "group": p["group"],
            "method": p["name"],
            "present_in_run": obs is not None,
        }
        for m in ["acc", "silh", "db", "ch", "ari_kmeans", "ari_agglo"]:
            pm = p.get(f"{m}_mean")
            ps = p.get(f"{m}_std")
            om = _safe_float(obs[f"{m}_mean"]) if obs is not None and f"{m}_mean" in obs else None
            os_ = _safe_float(obs[f"{m}_std"]) if obs is not None and f"{m}_std" in obs else None
            cmp_ = compare_value(om, os_, pm, ps)
            row[f"paper_{m}_mean"] = pm
            row[f"paper_{m}_std"] = ps
            row[f"obs_{m}_mean"] = om
            row[f"obs_{m}_std"] = os_
            row[f"{m}_abs_diff"] = cmp_["abs_diff"]
        s1_rows.append(row)

    return pd.DataFrame(t1_rows), pd.DataFrame(s1_rows)


def plot_table1_silhouette(t1_df: pd.DataFrame, out_path: Path) -> None:
    df = t1_df.sort_values("obs_silh_mean", ascending=True)
    y_pos = np.arange(len(df))
    h = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    ax.barh(
        y_pos + h / 2,
        df["paper_tableS1_silh_mean"],
        height=h,
        xerr=df["paper_tableS1_silh_std"],
        label="Paper (Table S.1 / Table 1)",
        color="#6c8ebf",
        alpha=0.88,
        capsize=3,
    )
    ax.barh(
        y_pos - h / 2,
        df["obs_silh_mean"],
        height=h,
        xerr=df["obs_silh_std"],
        label="Reproduced (Docker, unmodified upstream)",
        color="#e07a5f",
        alpha=0.92,
        capsize=3,
    )
    ax.axvline(0.35, color="#b22222", linestyle="--", linewidth=1.3, label="Falsification floor (0.35)")
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["method"])
    ax.set_xlabel("Silhouette Score (mean ± std over 100 half-dataset resamples)")
    ax.set_title("Table 1 Reproduction: Silhouette Score on 240 Synthetic Graphs (ER, RP, SBM, RG)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_multiseed(df_multi: pd.DataFrame, cfg: dict, out_path: Path) -> None:
    methods = [(m["key"], m["display_name"]) for m in cfg["table1_methods"]]
    seeds = df_multi["seed"].tolist()
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=180)

    palette = {
        "divcurves_shortest_path_distance": ("#1f77b4", "o", 2.4),
        "kernel_shortest_path": ("#ff7f0e", "s", 2.0),
        "graph_embedding_feathergraph": ("#2ca02c", "^", 1.5),
        "graph_embedding_netLSD": ("#9467bd", "D", 1.5),
        "spectral_zoo": ("#8c564b", "v", 1.4),
        "kernel_weisfeiler_lehman_optimal_assignment": ("#e377c2", "P", 1.4),
        "persistent_homology_vietoris_rips": ("#7f7f7f", "X", 1.4),
        "toper_all_sub": ("#bcbd22", "*", 1.4),
    }

    for key, label in methods:
        col_m = f"{key}__silh_mean"
        col_s = f"{key}__silh_std"
        if col_m not in df_multi.columns:
            continue
        color, marker, lw = palette.get(key, ("#333333", "o", 1.4))
        ax.errorbar(
            seeds,
            df_multi[col_m],
            yerr=df_multi[col_s],
            label=label,
            color=color,
            marker=marker,
            linewidth=lw,
            capsize=2.5,
            alpha=0.9,
        )

    ax.axhline(0.35, color="#b22222", linestyle="--", linewidth=1.3, label="Falsification floor (0.35)")
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=0.9)
    ax.set_xticks(seeds)
    ax.set_xlabel("Independent Regenerated Dataset Seed (240 graphs each, n=10..29)")
    ax.set_ylabel("Silhouette Score (mean ± resample std)")
    ax.set_title("Official Falsification Test: 10 Independently Regenerated Datasets")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_make_splits_diagnostic(df_leak: pd.DataFrame, t1_df: pd.DataFrame, out_path: Path) -> None:
    name_map = dict(zip(t1_df["method_key"], t1_df["method"]))
    df = df_leak.copy()
    df["method"] = df["method_key"].map(lambda k: name_map.get(k, k))
    df = df.sort_values("clean_10fold_outer_acc_mean", ascending=True)

    y_pos = np.arange(len(df))
    h = 0.27
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    ax.barh(
        y_pos + h,
        df["upstream_leaked_acc_mean"],
        height=h,
        xerr=df["upstream_leaked_acc_std"],
        label="Unmodified upstream make_splits (leaked)",
        color="#d95f02",
        alpha=0.88,
        capsize=2.5,
    )
    ax.barh(
        y_pos,
        df["fixed_inner_split_acc_mean"],
        height=h,
        xerr=df["fixed_inner_split_acc_std"],
        label="Leakage-fixed inner split",
        color="#1b9e77",
        alpha=0.90,
        capsize=2.5,
    )
    ax.barh(
        y_pos - h,
        df["clean_10fold_outer_acc_mean"],
        height=h,
        xerr=df["clean_10fold_outer_acc_std"],
        label="Clean 10-fold StratifiedGroupKFold (full train folds)",
        color="#7570b3",
        alpha=0.88,
        capsize=2.5,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["method"])
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("10-Fold Stratified Grouped CV 5-NN Accuracy (mean ± fold std)")
    ax.set_title("Diagnostic: Effect of Upstream `make_splits` Train/Test Index Leakage on Table 1 Accuracy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=True, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = json.loads((WORKSPACE / "configs" / "experiments.json").read_text(encoding="utf-8"))
    primary_csv = WORKSPACE / "artifacts" / "primary" / "res_df.csv"
    if not primary_csv.exists():
        raise FileNotFoundError(f"Primary run output missing: {primary_csv}")

    res_df = pd.read_csv(primary_csv, index_col=0)
    results_dir = WORKSPACE / "results"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t1_df, s1_df = build_table1_and_tableS1(cfg, res_df)
    t1_df.to_csv(results_dir / "table1_comparison.csv", index=False)
    s1_df.to_csv(results_dir / "tableS1_comparison.csv", index=False)

    # Evaluate primary unmodified run against official falsification criteria
    div_row = t1_df.loc[t1_df["method_key"] == "divcurves_shortest_path_distance"].iloc[0]
    base_rows = t1_df.loc[t1_df["method_key"] != "divcurves_shortest_path_distance"]
    best_base_row = base_rows.loc[base_rows["obs_silh_mean"].idxmax()]
    primary_check = evaluate_claim_falsification(
        float(div_row["obs_silh_mean"]),
        float(div_row["obs_silh_std"]),
        str(best_base_row["method"]),
        float(best_base_row["obs_silh_mean"]),
        float(best_base_row["obs_silh_std"]),
        min_silhouette=cfg["falsification"]["min_silhouette"],
    )

    # Secondary check on all Table S.1 baselines (excluding Diversity Curves / PCA variant)
    s1_baselines = s1_df.loc[s1_df["group"] != "Diversity Curves"].dropna(subset=["obs_silh_mean"])
    best_s1_base = s1_baselines.loc[s1_baselines["obs_silh_mean"].idxmax()]
    primary_s1_check = evaluate_claim_falsification(
        float(div_row["obs_silh_mean"]),
        float(div_row["obs_silh_std"]),
        str(best_s1_base["method"]),
        float(best_s1_base["obs_silh_mean"]),
        float(best_s1_base["obs_silh_std"]),
        min_silhouette=cfg["falsification"]["min_silhouette"],
    )

    # Optional multi-seed sensitivity check
    multi_csv = results_dir / "sensitivity_multiseed.csv"
    multi_summary = None
    if multi_csv.exists():
        df_multi = pd.read_csv(multi_csv)
        n_seeds = len(df_multi)
        n_pass = int(df_multi["passes_claim"].sum())
        n_above_035 = int(df_multi["passes_min_035"].sum())
        n_gt_max_std = int(df_multi["passes_gt_max_std"].sum())
        n_gt_comb_std = int(df_multi["passes_gt_combined_std"].sum())
        multi_summary = {
            "n_seeds": n_seeds,
            "n_pass_all_criteria": n_pass,
            "n_above_035": n_above_035,
            "n_margin_gt_max_std": n_gt_max_std,
            "n_margin_gt_combined_std": n_gt_comb_std,
            "divcurves_silh_across_seeds_mean": float(df_multi["divcurves_shortest_path_distance__silh_mean"].mean()),
            "divcurves_silh_across_seeds_std": float(df_multi["divcurves_shortest_path_distance__silh_mean"].std(ddof=1)),
            "divcurves_silh_across_seeds_min": float(df_multi["divcurves_shortest_path_distance__silh_mean"].min()),
            "divcurves_silh_across_seeds_max": float(df_multi["divcurves_shortest_path_distance__silh_mean"].max()),
            "best_baseline_silh_across_seeds_mean": float(df_multi["best_baseline_silh_mean"].mean()),
            "best_baseline_silh_across_seeds_std": float(df_multi["best_baseline_silh_mean"].std(ddof=1)),
            "margin_across_seeds_mean": float(df_multi["div_minus_best_baseline"].mean()),
            "margin_across_seeds_min": float(df_multi["div_minus_best_baseline"].min()),
            "margin_across_seeds_max": float(df_multi["div_minus_best_baseline"].max()),
        }
        plot_multiseed(df_multi, cfg, fig_dir / "multiseed_robustness.png")

    # Optional make_splits CV leakage check
    leak_csv = results_dir / "make_splits_diagnostic.csv"
    leak_json = results_dir / "make_splits_leakage_summary.json"
    leak_summary = None
    if leak_csv.exists():
        df_leak = pd.read_csv(leak_csv)
        plot_make_splits_diagnostic(df_leak, t1_df, fig_dir / "make_splits_leakage_diagnostic.png")
        if leak_json.exists():
            leak_summary = json.loads(leak_json.read_text(encoding="utf-8"))

    # Copy primary PCA figure
    pca_src = WORKSPACE / "artifacts" / "primary" / "divcurves_pca_shortest_path_distance.png"
    if pca_src.exists():
        shutil.copy2(pca_src, fig_dir / "pca_diversity_curves.png")

    plot_table1_silhouette(t1_df, fig_dir / "table1_silhouette_comparison.png")

    # Determine verdict
    all_t1_present = bool(t1_df["obs_silh_mean"].notna().all())
    if not all_t1_present:
        verdict = "inconclusive"
        reason = "One or more Table 1 methods produced missing/NaN silhouette scores."
    elif primary_check["passes_claim"] and (multi_summary is None or multi_summary["n_pass_all_criteria"] == multi_summary["n_seeds"]):
        verdict = "verified"
        reason = (
            f"Primary unmodified run reproduces Diversity Curves silhouette "
            f"{primary_check['div_silh_mean']:.3f} ± {primary_check['div_silh_std']:.3f} "
            f"(paper: 0.423 ± 0.034; Table 1: 0.42 ± 0.03), exceeding best baseline "
            f"{primary_check['best_baseline_name']} ({primary_check['best_baseline_silh_mean']:.3f} ± "
            f"{primary_check['best_baseline_silh_std']:.3f}, paper: 0.284 ± 0.044) by "
            f"+{primary_check['margin']:.3f} (> resample std). "
        )
        if multi_summary is not None:
            reason += (
                f"Across all {multi_summary['n_seeds']}/{multi_summary['n_seeds']} independently regenerated "
                f"240-graph datasets, Diversity Curves silhouette stays in "
                f"[{multi_summary['divcurves_silh_across_seeds_min']:.3f}, "
                f"{multi_summary['divcurves_silh_across_seeds_max']:.3f}] "
                f"(mean {multi_summary['divcurves_silh_across_seeds_mean']:.3f} ± "
                f"{multi_summary['divcurves_silh_across_seeds_std']:.3f}, all >= 0.35) "
                f"and exceeds the best baseline by +{multi_summary['margin_across_seeds_min']:.3f} to "
                f"+{multi_summary['margin_across_seeds_max']:.3f}."
            )
    elif (not primary_check["passes_claim"]) or (multi_summary is not None and multi_summary["n_pass_all_criteria"] < multi_summary["n_seeds"] / 2):
        verdict = "falsified"
        reason = "Observed diversity-curve silhouette score violates the official falsification threshold."
    else:
        verdict = "inconclusive"
        reason = "Mixed outcome between primary run and regenerated-dataset sensitivity runs."

    verdict_payload = {
        "arxiv_id": cfg["paper"]["arxiv_id"],
        "version": cfg["paper"]["version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "reason": reason,
        "primary_table1_check": primary_check,
        "primary_tableS1_check": primary_s1_check,
        "multiseed_sensitivity": multi_summary,
        "make_splits_leakage": {
            "upstream_total_leaked_test_instances_across_10_folds": leak_summary["upstream_total_leaked_test_instances_across_10_folds"],
            "upstream_mean_test_fraction_leaked": leak_summary["upstream_mean_test_fraction_leaked"],
            "fixed_total_leaked_test_instances_across_10_folds": leak_summary["fixed_total_leaked_test_instances_across_10_folds"],
        } if leak_summary else None,
    }
    (results_dir / "verdict_summary.json").write_text(json.dumps(verdict_payload, indent=2) + "\n", encoding="utf-8")

    # Markdown summary report
    lines = [
        f"# Reproduction Summary — *Diversity Curves for Graph Representation Learning* (`arXiv:2605.06466v2`)",
        "",
        f"**Verdict:** `{verdict}`",
        "",
        f"> {reason}",
        "",
        "## Table 1 Comparison (Primary Unmodified Upstream Run, 240 Graphs)",
        "",
        "| Method | Paper Table 1 Silh. | Paper Table S.1 Silh. | Observed Silh. | Δ Silh. | Paper Table S.1 Acc. | Observed Acc. | Δ Acc. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in t1_df.iterrows():
        lines.append(
            f"| {r['method']} | {r['paper_table1_silh_mean']:.2f} ± {r['paper_table1_silh_std']:.2f} "
            f"| {r['paper_tableS1_silh_mean']:.3f} ± {r['paper_tableS1_silh_std']:.3f} "
            f"| {r['obs_silh_mean']:.3f} ± {r['obs_silh_std']:.3f} "
            f"| {r['silh_abs_diff']:+.3f} "
            f"| {r['paper_tableS1_acc_mean']:.3f} ± {r['paper_tableS1_acc_std']:.3f} "
            f"| {r['obs_acc_mean']:.3f} ± {r['obs_acc_std']:.3f} "
            f"| {r['acc_abs_diff']:+.3f} |"
        )

    if multi_summary is not None:
        lines.extend([
            "",
            f"## Official Falsification Test: {multi_summary['n_seeds']} Independently Regenerated 240-Graph Datasets",
            "",
            f"- **Pass rate (DivCurves ≥ 0.35 AND margin > max/combined resample std):** "
            f"**{multi_summary['n_pass_all_criteria']}/{multi_summary['n_seeds']}**",
            f"- **Diversity Curves silhouette across seeds:** "
            f"{multi_summary['divcurves_silh_across_seeds_mean']:.3f} ± {multi_summary['divcurves_silh_across_seeds_std']:.3f} "
            f"(min {multi_summary['divcurves_silh_across_seeds_min']:.3f}, max {multi_summary['divcurves_silh_across_seeds_max']:.3f})",
            f"- **Best baseline silhouette across seeds:** "
            f"{multi_summary['best_baseline_silh_across_seeds_mean']:.3f} ± {multi_summary['best_baseline_silh_across_seeds_std']:.3f}",
            f"- **Margin (DivCurves − Best Baseline):** "
            f"+{multi_summary['margin_across_seeds_mean']:.3f} "
            f"(range +{multi_summary['margin_across_seeds_min']:.3f} to +{multi_summary['margin_across_seeds_max']:.3f})",
        ])

    if leak_summary is not None and leak_csv.exists():
        df_leak = pd.read_csv(leak_csv)
        name_map = dict(zip(t1_df["method_key"], t1_df["method"]))
        lines.extend([
            "",
            "## Secondary Diagnostic: Upstream `make_splits` CV Index-Leakage Caveat (Accuracy Column Only)",
            "",
            f"In unmodified `diversity_curves/utils.py` (`make_splits`, lines 53–61), `GroupShuffleSplit` positional indices "
            f"(`0..215`) are stored directly as training indices without mapping through `train_ok_split[...]`. "
            f"Across the 10 folds, this leaks **{leak_summary['upstream_total_leaked_test_instances_across_10_folds']}/240** "
            f"test graphs ({100 * leak_summary['upstream_mean_test_fraction_leaked']:.1f}% mean per fold) into training and excludes "
            f"indices 216–239. **This does not affect Silhouette Score or any clustering metric** (the official claim), "
            f"but it does affect the Accuracy column of Table 1:",
            "",
            "| Method | Unmodified Upstream Acc. (Leaked) | Leakage-Fixed Inner Split Acc. | Clean 10-Fold Outer Acc. | Δ (Clean − Leaked) |",
            "|---|---:|---:|---:|---:|",
        ])
        for _, r in df_leak.iterrows():
            mname = name_map.get(r["method_key"], r["method_key"])
            lines.append(
                f"| {mname} | {r['upstream_leaked_acc_mean']:.3f} ± {r['upstream_leaked_acc_std']:.3f} "
                f"| {r['fixed_inner_split_acc_mean']:.3f} ± {r['fixed_inner_split_acc_std']:.3f} "
                f"| {r['clean_10fold_outer_acc_mean']:.3f} ± {r['clean_10fold_outer_acc_std']:.3f} "
                f"| {r['delta_outer_minus_upstream']:+.3f} |"
            )

    (results_dir / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary complete. Verdict: {verdict}")
    print(reason)


if __name__ == "__main__":
    main()
