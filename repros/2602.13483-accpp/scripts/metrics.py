"""Core metric, statistical aggregation, and algorithmic verification utilities.

Pure-Python/NumPy/NetworkX module (no GPU or Modal dependency) for:
1. Aggregating Table 1 graph sizes (N_traced, mean, SD, SE, ratios vs paper).
2. Evaluating Figure 23 canonical reference-circuit Precision/Recall/F1.
3. Evaluating official claim-card falsification & verdict criteria.
4. Independently checking unified bilinear QK equivalence and softmax IG completeness.
"""

from __future__ import annotations

import ast
import glob
import math
import os
from typing import Any

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Graph size aggregation (Table 1 & Appendix E Figures 18-19)
# ---------------------------------------------------------------------------


def compute_graph_stats_from_counts(
    node_counts: list[int],
    edge_counts: list[int],
) -> dict[str, Any]:
    """Compute mean, sample SD (ddof=1), SE (SD / sqrt(N)), and median."""
    if len(node_counts) != len(edge_counts):
        raise ValueError("node_counts and edge_counts must have the same length.")
    n = len(node_counts)
    if n == 0:
        return {
            "n_traced": 0,
            "nodes_mean": None,
            "nodes_sd": None,
            "nodes_se": None,
            "nodes_median": None,
            "edges_mean": None,
            "edges_sd": None,
            "edges_se": None,
            "edges_median": None,
        }

    nodes = np.asarray(node_counts, dtype=float)
    edges = np.asarray(edge_counts, dtype=float)
    ddof = 1 if n > 1 else 0
    nodes_sd = float(np.std(nodes, ddof=ddof))
    edges_sd = float(np.std(edges, ddof=ddof))
    return {
        "n_traced": n,
        "nodes_mean": float(np.mean(nodes)),
        "nodes_sd": nodes_sd,
        "nodes_se": float(nodes_sd / math.sqrt(n)),
        "nodes_median": float(np.median(nodes)),
        "edges_mean": float(np.mean(edges)),
        "edges_sd": edges_sd,
        "edges_se": float(edges_sd / math.sqrt(n)),
        "edges_median": float(np.median(edges)),
    }


def summarize_graphml_dir(graph_dir: str) -> dict[str, Any]:
    """Load all *.graphml files in a directory and summarize sizes + in-degrees."""
    files = sorted(glob.glob(os.path.join(graph_dir, "*.graphml")))
    node_counts: list[int] = []
    edge_counts: list[int] = []
    in_degrees: list[int] = []
    prompt_files: list[str] = []

    for fp in files:
        G = nx.read_graphml(fp, force_multigraph=True)
        node_counts.append(G.number_of_nodes())
        edge_counts.append(G.number_of_edges())
        in_degrees.extend(int(d) for _, d in G.in_degree() if d > 0)
        prompt_files.append(os.path.basename(fp))

    stats = compute_graph_stats_from_counts(node_counts, edge_counts)
    stats["files_count"] = len(files)
    stats["node_counts"] = node_counts
    stats["edge_counts"] = edge_counts
    stats["in_degrees"] = in_degrees
    return stats


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return float(num / den)


def _se_zdiff(
    obs_mean: float | None,
    obs_se: float | None,
    paper_mean: float,
    paper_se: float,
) -> float | None:
    if obs_mean is None or obs_se is None:
        return None
    denom = math.sqrt(obs_se ** 2 + paper_se ** 2)
    if denom == 0:
        return 0.0 if obs_mean == paper_mean else float("inf")
    return float((obs_mean - paper_mean) / denom)


def compare_table1_setting(
    setting_cfg: dict[str, Any],
    acc_stats: dict[str, Any] | None,
    accpp_stats: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare observed ACC and ACC++ graph stats against Table 1 targets."""
    p = setting_cfg["paper"]
    acc_n = acc_stats["nodes_mean"] if acc_stats else None
    acc_n_se = acc_stats["nodes_se"] if acc_stats else None
    acc_e = acc_stats["edges_mean"] if acc_stats else None
    acc_e_se = acc_stats["edges_se"] if acc_stats else None
    acc_cnt = acc_stats["n_traced"] if acc_stats else 0

    accpp_n = accpp_stats["nodes_mean"] if accpp_stats else None
    accpp_n_se = accpp_stats["nodes_se"] if accpp_stats else None
    accpp_e = accpp_stats["edges_mean"] if accpp_stats else None
    accpp_e_se = accpp_stats["edges_se"] if accpp_stats else None
    accpp_cnt = accpp_stats["n_traced"] if accpp_stats else 0

    return {
        "id": setting_cfg["id"],
        "task": setting_cfg["task"],
        "model": setting_cfg["model_short"],
        "n_prompts_config": setting_cfg["n_prompts"],
        "expected_n_traced": setting_cfg["expected_n_traced"],
        "acc_n_traced": acc_cnt,
        "accpp_n_traced": accpp_cnt,
        "paper_acc_nodes": p["acc_nodes_mean"],
        "paper_acc_nodes_se": p["acc_nodes_se"],
        "obs_acc_nodes": acc_n,
        "obs_acc_nodes_se": acc_n_se,
        "obs_acc_nodes_sd": acc_stats["nodes_sd"] if acc_stats else None,
        "paper_accpp_nodes": p["accpp_nodes_mean"],
        "paper_accpp_nodes_se": p["accpp_nodes_se"],
        "obs_accpp_nodes": accpp_n,
        "obs_accpp_nodes_se": accpp_n_se,
        "obs_accpp_nodes_sd": accpp_stats["nodes_sd"] if accpp_stats else None,
        "paper_acc_edges": p["acc_edges_mean"],
        "paper_acc_edges_se": p["acc_edges_se"],
        "obs_acc_edges": acc_e,
        "obs_acc_edges_se": acc_e_se,
        "obs_acc_edges_sd": acc_stats["edges_sd"] if acc_stats else None,
        "paper_accpp_edges": p["accpp_edges_mean"],
        "paper_accpp_edges_se": p["accpp_edges_se"],
        "obs_accpp_edges": accpp_e,
        "obs_accpp_edges_se": accpp_e_se,
        "obs_accpp_edges_sd": accpp_stats["edges_sd"] if accpp_stats else None,
        "paper_node_ratio": _safe_ratio(p["acc_nodes_mean"], p["accpp_nodes_mean"]),
        "obs_node_ratio": _safe_ratio(acc_n, accpp_n),
        "paper_edge_ratio": _safe_ratio(p["acc_edges_mean"], p["accpp_edges_mean"]),
        "obs_edge_ratio": _safe_ratio(acc_e, accpp_e),
        "z_acc_nodes": _se_zdiff(acc_n, acc_n_se, p["acc_nodes_mean"], p["acc_nodes_se"]),
        "z_accpp_nodes": _se_zdiff(accpp_n, accpp_n_se, p["accpp_nodes_mean"], p["accpp_nodes_se"]),
        "z_acc_edges": _se_zdiff(acc_e, acc_e_se, p["acc_edges_mean"], p["acc_edges_se"]),
        "z_accpp_edges": _se_zdiff(accpp_e, accpp_e_se, p["accpp_edges_mean"], p["accpp_edges_se"]),
        "complete": bool(acc_cnt > 0 and accpp_cnt > 0),
    }


# ---------------------------------------------------------------------------
# Reference-circuit Precision / Recall / F1 (Figure 23)
# ---------------------------------------------------------------------------


def compute_precision_recall_f1(
    retrieved: set[tuple[int, int | str]] | list[tuple[int, int | str]],
    reference: set[tuple[int, int | str]] | list[tuple[int, int | str]],
) -> dict[str, float | int]:
    """Compute set-level Precision, Recall, and F1 against a reference circuit."""
    ret_set = set(retrieved)
    ref_set = set(reference)
    tp = len(ret_set & ref_set)
    precision = (tp / len(ret_set)) if ret_set else 0.0
    recall = (tp / len(ref_set)) if ref_set else 0.0
    if precision == 0.0 and recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "tp": tp,
        "n_retrieved": len(ret_set),
        "n_reference": len(ref_set),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def extract_components_from_graph(
    G: nx.Graph,
    exclude_types: tuple[str, ...] = ("AH bias", "Embedding"),
) -> set[tuple[int, int | str]]:
    """Extract unique (layer, head_or_MLP) tuples from a traced/pruned GraphML."""
    comps: set[tuple[int, int | str]] = set()
    for node in G.nodes():
        node_tuple = ast.literal_eval(node) if isinstance(node, str) else node
        if not isinstance(node_tuple, tuple) or len(node_tuple) != 4:
            continue
        layer, comp_id, _, _ = node_tuple
        if comp_id in exclude_types:
            continue
        comps.add((int(layer), comp_id))
    return comps


# ---------------------------------------------------------------------------
# Official claim-card verdict evaluator
# ---------------------------------------------------------------------------


def evaluate_claim_verdict(
    table1_rows: list[dict[str, Any]],
    fig23_rows: list[dict[str, Any]],
    expected_table1_count: int = 8,
    expected_fig23_count: int = 4,
) -> dict[str, Any]:
    """Evaluate observed results against official claim-card criteria.

    Returns one of: 'verified', 'falsified', 'inconclusive' with structured
    diagnostics. Never returns 'verified' when required settings are missing.
    """
    reasons: list[str] = []
    falsification_triggers: list[str] = []

    completed_t1 = [r for r in table1_rows if r.get("complete")]
    by_id = {r["id"]: r for r in table1_rows}

    # Check GPT-2 Small IOI explicit falsification criterion from claim card
    gpt2_ioi = by_id.get("gpt2-small__ioi")
    if gpt2_ioi and gpt2_ioi.get("complete"):
        node_ratio = gpt2_ioi["obs_node_ratio"]
        edge_diff_se = None
        if (
            gpt2_ioi["obs_acc_edges"] is not None
            and gpt2_ioi["obs_accpp_edges"] is not None
            and gpt2_ioi["obs_acc_edges_se"] is not None
            and gpt2_ioi["obs_accpp_edges_se"] is not None
        ):
            comb_se = math.sqrt(
                gpt2_ioi["obs_acc_edges_se"] ** 2 + gpt2_ioi["obs_accpp_edges_se"] ** 2
            )
            edge_diff_se = (
                (gpt2_ioi["obs_acc_edges"] - gpt2_ioi["obs_accpp_edges"]) / comb_se
                if comb_se > 0
                else float("inf")
            )
        if node_ratio is None or node_ratio < 1.5:
            falsification_triggers.append(
                f"GPT-2 Small IOI node ratio ({node_ratio}) is below 1.5x threshold."
            )
        if edge_diff_se is not None and edge_diff_se <= 3.0:
            falsification_triggers.append(
                f"GPT-2 Small IOI edge reduction ({edge_diff_se:.2f} SE) is within 3 SE."
            )

    # Check all completed settings show smaller ACC++ graphs
    for r in completed_t1:
        if r["obs_node_ratio"] is not None and r["obs_node_ratio"] <= 1.0:
            falsification_triggers.append(
                f"{r['id']}: ACC++ nodes ({r['obs_accpp_nodes']:.1f}) >= ACC nodes ({r['obs_acc_nodes']:.1f})."
            )
        if r["obs_edge_ratio"] is not None and r["obs_edge_ratio"] <= 1.0:
            falsification_triggers.append(
                f"{r['id']}: ACC++ edges ({r['obs_accpp_edges']:.1f}) >= ACC edges ({r['obs_acc_edges']:.1f})."
            )

    # Check Figure 23 P/R/F1 comparability (flag if ACC++ drops >0.10 F1 below ACC on IOI)
    completed_f23 = [
        r for r in fig23_rows
        if r.get("obs_acc_f1") is not None and r.get("obs_accpp_f1") is not None
    ]
    for r in completed_f23:
        f1_drop = r["obs_acc_f1"] - r["obs_accpp_f1"]
        if f1_drop > 0.10:
            falsification_triggers.append(
                f"{r['id']}: ACC++ F1 ({r['obs_accpp_f1']:.4f}) drops {f1_drop:.4f} below ACC F1 ({r['obs_acc_f1']:.4f})."
            )

    if falsification_triggers:
        return {
            "verdict": "falsified",
            "completed_table1": len(completed_t1),
            "expected_table1": expected_table1_count,
            "completed_fig23": len(completed_f23),
            "expected_fig23": expected_fig23_count,
            "reasons": falsification_triggers,
        }

    if len(completed_t1) < expected_table1_count or len(completed_f23) < expected_fig23_count:
        reasons.append(
            f"Incomplete coverage: {len(completed_t1)}/{expected_table1_count} Table 1 settings "
            f"and {len(completed_f23)}/{expected_fig23_count} Figure 23 settings completed."
        )
        return {
            "verdict": "inconclusive",
            "completed_table1": len(completed_t1),
            "expected_table1": expected_table1_count,
            "completed_fig23": len(completed_f23),
            "expected_fig23": expected_fig23_count,
            "reasons": reasons,
        }

    reasons.append(
        f"All {expected_table1_count}/{expected_table1_count} Table 1 settings show substantial "
        f"ACC++ node/edge reductions over ACC, and all {expected_fig23_count}/{expected_fig23_count} "
        f"Figure 23 settings preserve comparable reference-circuit Precision/Recall/F1."
    )
    return {
        "verdict": "verified",
        "completed_table1": len(completed_t1),
        "expected_table1": expected_table1_count,
        "completed_fig23": len(completed_f23),
        "expected_fig23": expected_fig23_count,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy algorithmic reference checks (Appendices B & C)
# ---------------------------------------------------------------------------


def direct_attention_score_np(
    x_d: np.ndarray,
    x_s: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    b_Q: np.ndarray | None = None,
    b_K: np.ndarray | None = None,
    R_d: np.ndarray | None = None,
    R_s: np.ndarray | None = None,
) -> float:
    """Direct pre-softmax score: ((x_d^T W_Q + b_Q^T) R_d) ((x_s^T W_K + b_K^T) R_s)^T."""
    q = x_d @ W_Q
    k = x_s @ W_K
    if b_Q is not None:
        q = q + b_Q
    if b_K is not None:
        k = k + b_K
    if R_d is not None:
        q = q @ R_d
    if R_s is not None:
        k = k @ R_s
    return float(q @ k)


def unified_bilinear_attention_score_np(
    x_d: np.ndarray,
    x_s: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    b_Q: np.ndarray | None = None,
    b_K: np.ndarray | None = None,
    R_d: np.ndarray | None = None,
    R_s: np.ndarray | None = None,
) -> float:
    """Appendix B.3 unified bilinear form with fixed Omega = W_Q @ W_K^T."""
    D = x_d.shape[0]
    W_Q_pinv = np.linalg.pinv(W_Q)
    W_K_pinv = np.linalg.pinv(W_K)
    Omega = W_Q @ W_K.T

    c_d = (b_Q @ W_Q_pinv) if b_Q is not None else np.zeros(D)
    c_s = (W_K_pinv.T @ b_K) if b_K is not None else np.zeros(D)
    M_d = (W_Q @ R_d @ W_Q_pinv) if R_d is not None else np.eye(D)
    M_s = (W_K_pinv.T @ R_s.T @ W_K.T) if R_s is not None else np.eye(D)

    x_d_tilde = (x_d + c_d) @ M_d
    x_s_tilde = M_s @ (x_s + c_s)
    return float(x_d_tilde @ Omega @ x_s_tilde)


def ig_softmax_attributions_np(
    C: np.ndarray,
    s: int,
    T: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Appendix C.4 closed-form softmax Integrated Gradients (trapezoidal rule).

    Args:
        C: Contribution matrix of shape (Q, d) already scaled by 1/sqrt(R)
           (so S = C.sum(axis=0) is the scaled score vector).
        s: Target source index in [0, d).
        T: Number of quadrature intervals.

    Returns:
        (ig_scores, probs_at_1)
    """
    C = np.asarray(C, dtype=np.float64)
    S = C.sum(axis=0)
    alphas = np.linspace(0.0, 1.0, T + 1)
    Z = alphas[:, None] * S[None, :]
    Z_shift = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shift)
    P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)  # (T+1, d)
    p_s = P[:, s]  # (T+1,)
    M = C @ P.T  # (Q, T+1)
    weighted = (C[:, [s]] - M) * p_s[None, :]
    h = 1.0 / T
    ig = h * (0.5 * weighted[:, 0] + weighted[:, 1:-1].sum(axis=1) + 0.5 * weighted[:, -1])
    return ig, P[-1]
