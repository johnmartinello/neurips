"""Focused unit tests for Table 1 aggregation, Figure 23 P/R/F1, verdict logic, and PII scanning."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import networkx as nx
import pytest

REPRO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPRO_ROOT / "scripts"))

from metrics import (
    compare_table1_setting,
    compute_graph_stats_from_counts,
    compute_precision_recall_f1,
    evaluate_claim_verdict,
    extract_components_from_graph,
    summarize_graphml_dir,
)
from scrub_pii import scan_directory


def test_graph_stats_se_and_sd():
    # Values [10, 20, 30, 40]: mean=25, sample sd = sqrt(500/3), se = sd / 2
    stats = compute_graph_stats_from_counts([10, 20, 30, 40], [100, 100, 100, 100])
    assert stats["n_traced"] == 4
    assert math.isclose(stats["nodes_mean"], 25.0)
    expected_sd = math.sqrt(500.0 / 3.0)
    assert math.isclose(stats["nodes_sd"], expected_sd, rel_tol=1e-9)
    assert math.isclose(stats["nodes_se"], expected_sd / 2.0, rel_tol=1e-9)
    assert stats["edges_sd"] == 0.0
    assert stats["edges_se"] == 0.0


def test_graph_stats_empty():
    stats = compute_graph_stats_from_counts([], [])
    assert stats["n_traced"] == 0
    assert stats["nodes_mean"] is None


def test_summarize_graphml_dir(tmp_path: Path):
    g1 = nx.MultiDiGraph()
    g1.add_edge("(0, 1, 'end', 'IO')", "('IO-S direction', 'end')", type="d", weight=1.0)
    g1.add_edge("(0, 1, 'end', 'IO')", "('IO-S direction', 'end')", type="s", weight=0.5)
    nx.write_graphml(g1, tmp_path / "p0.graphml")

    g2 = nx.MultiDiGraph()
    g2.add_edge("(0, 1, 'end', 'IO')", "('IO-S direction', 'end')", type="d", weight=1.0)
    g2.add_edge("(1, 'MLP', 'end', 'end')", "('IO-S direction', 'end')", type="d", weight=0.5)
    g2.add_edge("(0, 'Embedding', 'IO', 'IO')", "(0, 1, 'end', 'IO')", type="s", weight=0.2)
    nx.write_graphml(g2, tmp_path / "p1.graphml")

    stats = summarize_graphml_dir(str(tmp_path))
    assert stats["n_traced"] == 2
    assert math.isclose(stats["nodes_mean"], 3.0)  # (2 + 4) / 2
    assert math.isclose(stats["edges_mean"], 2.5)  # (2 + 3) / 2

    comps = extract_components_from_graph(g2, exclude_types=("AH bias", "Embedding"))
    assert comps == {(0, 1), (1, "MLP")}


def test_precision_recall_f1_matches_paper_fig23_gpt2_ioi():
    # Paper Figure 23 GPT-2 Small IOI: ACC++ retrieved 34 heads, 19 in Path Patching (26 heads)
    ref = [(l, h) for l in range(2) for h in range(13)]  # 26 distinct heads
    retrieved = ref[:19] + [(9, i) for i in range(15)]   # 19 TP + 15 FP = 34
    m = compute_precision_recall_f1(retrieved, ref)
    assert m["tp"] == 19
    assert math.isclose(m["precision"], 19 / 34, abs_tol=1e-6)
    assert math.isclose(m["recall"], 19 / 26, abs_tol=1e-6)
    assert math.isclose(m["f1"], 38 / 60, abs_tol=1e-6)


def test_verdict_incomplete_is_inconclusive():
    cfg = json.loads((REPRO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    s0 = cfg["table1_settings"][1]  # gpt2-small__ioi
    row = compare_table1_setting(
        s0,
        {"n_traced": 230, "nodes_mean": 205.0, "nodes_sd": 30.0, "nodes_se": 2.0, "edges_mean": 639.0, "edges_sd": 136.0, "edges_se": 9.0},
        {"n_traced": 230, "nodes_mean": 85.0, "nodes_sd": 15.0, "nodes_se": 1.0, "edges_mean": 154.0, "edges_sd": 45.0, "edges_se": 3.0},
    )
    verdict = evaluate_claim_verdict([row], [])
    assert verdict["verdict"] == "inconclusive"
    assert verdict["completed_table1"] == 1


def test_verdict_falsified_on_small_node_ratio():
    cfg = json.loads((REPRO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    s0 = cfg["table1_settings"][1]  # gpt2-small__ioi
    row = compare_table1_setting(
        s0,
        {"n_traced": 230, "nodes_mean": 100.0, "nodes_sd": 15.0, "nodes_se": 1.0, "edges_mean": 200.0, "edges_sd": 30.0, "edges_se": 2.0},
        {"n_traced": 230, "nodes_mean": 85.0, "nodes_sd": 15.0, "nodes_se": 1.0, "edges_mean": 154.0, "edges_sd": 30.0, "edges_se": 2.0},
    )
    # node_ratio = 100/85 = 1.176 < 1.5 -> falsified
    verdict = evaluate_claim_verdict([row], [])
    assert verdict["verdict"] == "falsified"


def test_verdict_verified_when_all_8_and_4_match_paper():
    cfg = json.loads((REPRO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    t1_rows = []
    f23_rows = []
    for s in cfg["table1_settings"]:
        p = s["paper"]
        t1_rows.append(
            compare_table1_setting(
                s,
                {
                    "n_traced": s["expected_n_traced"],
                    "nodes_mean": float(p["acc_nodes_mean"]),
                    "nodes_sd": float(p["acc_nodes_se"] * math.sqrt(s["expected_n_traced"])),
                    "nodes_se": float(p["acc_nodes_se"]),
                    "edges_mean": float(p["acc_edges_mean"]),
                    "edges_sd": float(p["acc_edges_se"] * math.sqrt(s["expected_n_traced"])),
                    "edges_se": float(p["acc_edges_se"]),
                },
                {
                    "n_traced": s["expected_n_traced"],
                    "nodes_mean": float(p["accpp_nodes_mean"]),
                    "nodes_sd": float(p["accpp_nodes_se"] * math.sqrt(s["expected_n_traced"])),
                    "nodes_se": float(p["accpp_nodes_se"]),
                    "edges_mean": float(p["accpp_edges_mean"]),
                    "edges_sd": float(p["accpp_edges_se"] * math.sqrt(s["expected_n_traced"])),
                    "edges_se": float(p["accpp_edges_se"]),
                },
            )
        )
        if s.get("has_fig23"):
            pf = s["paper_fig23"]
            f23_rows.append({
                "id": s["id"],
                "obs_acc_f1": pf["acc"]["f1"],
                "obs_accpp_f1": pf["accpp"]["f1"],
            })

    verdict = evaluate_claim_verdict(t1_rows, f23_rows)
    assert verdict["verdict"] == "verified"


def test_pii_scanner_flags_tokens_and_home_paths(tmp_path: Path):
    (tmp_path / "clean.txt").write_text("No secrets here, just metrics: 85 +/- 1.\n", encoding="utf-8")
    assert scan_directory(tmp_path) == []

    fake_tok = "hf" + "_" + ("x" * 28)
    fake_win_path = "C:" + "\\Users\\" + "ExampleUser\\secret"
    (tmp_path / "dirty.log").write_text(
        f"token={fake_tok}\npath={fake_win_path}\n",
        encoding="utf-8",
    )
    findings = scan_directory(tmp_path)
    kinds = {f["kind"] for f in findings}
    assert "hf_token" in kinds
    assert "windows_home_path" in kinds


def test_summarize_results_end_to_end(tmp_path: Path):
    from summarize_results import summarize

    cfg = json.loads((REPRO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    raw = {"graph_stats": {"acc": {}, "accpp": {}}, "fig23": {"acc": {}, "accpp": {}}}
    for s in cfg["table1_settings"]:
        sid = s["id"]
        p = s["paper"]
        n = s["expected_n_traced"]
        raw["graph_stats"]["acc"][sid] = {
            "n_traced": n,
            "nodes_mean": float(p["acc_nodes_mean"]),
            "nodes_sd": float(p["acc_nodes_se"] * math.sqrt(n)),
            "nodes_se": float(p["acc_nodes_se"]),
            "edges_mean": float(p["acc_edges_mean"]),
            "edges_sd": float(p["acc_edges_se"] * math.sqrt(n)),
            "edges_se": float(p["acc_edges_se"]),
        }
        raw["graph_stats"]["accpp"][sid] = {
            "n_traced": n,
            "nodes_mean": float(p["accpp_nodes_mean"]),
            "nodes_sd": float(p["accpp_nodes_se"] * math.sqrt(n)),
            "nodes_se": float(p["accpp_nodes_se"]),
            "edges_mean": float(p["accpp_edges_mean"]),
            "edges_sd": float(p["accpp_edges_se"] * math.sqrt(n)),
            "edges_se": float(p["accpp_edges_se"]),
        }
        if s.get("has_fig23"):
            pf = s["paper_fig23"]
            raw["fig23"]["acc"][sid] = {"threshold": 0.2, **pf["acc"]}
            raw["fig23"]["accpp"][sid] = {"threshold": 0.1, **pf["accpp"]}

    raw_path = tmp_path / "modal_raw_summary.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    out_dir = tmp_path / "results"
    verdict = summarize(raw_path, REPRO_ROOT / "configs" / "experiments.json", out_dir)

    assert verdict["verdict"] == "verified"
    assert (out_dir / "table1_reproduced.csv").exists()
    assert (out_dir / "table1_reproduced.md").exists()
    assert (out_dir / "fig23_reproduced.csv").exists()
    assert (out_dir / "fig23_reproduced.md").exists()
    assert (out_dir / "verdict_summary.json").exists()
    assert (out_dir / "figures" / "table1_nodes_edges_comparison.png").exists()
    assert (out_dir / "figures" / "fig23_circuit_comparison.png").exists()
