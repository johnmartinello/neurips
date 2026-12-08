"""Independent reference implementations of Diversity Curves metrics and comparison helpers.

Provides clean, pure NumPy/SciPy/NetworkX/scikit-learn checks that are independent of
upstream `diversity_curves` and `magnipy`, used by unit tests and result summarization.
"""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
from sklearn.metrics import silhouette_score


def compute_spread_from_distance_matrix(dist_matrix: np.ndarray, t: float = 1.0) -> float:
    """Compute metric-space spread (Paper Eq. 1) from a symmetric pairwise distance matrix.

    Div(G) = sum_x 1 / sum_y exp(-t * d(x, y)).
    Unreachable pairs (d = inf) contribute exp(-inf) = 0.
    """
    D = np.asarray(dist_matrix, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"Distance matrix must be square 2D, got shape {D.shape}")
    if D.shape[0] == 0:
        return 0.0
    Z = np.exp(-float(t) * D)
    row_sums = np.sum(Z, axis=1)
    return float(np.sum(1.0 / row_sums))


def compute_graph_shortest_path_spread(G: nx.Graph, t: float = 1.0) -> float:
    """Compute shortest-path spread of an unweighted graph G by summing over connected components."""
    if G.number_of_nodes() == 0:
        return 0.0
    total = 0.0
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        if sub.number_of_nodes() == 1:
            total += 1.0
        else:
            D = nx.floyd_warshall_numpy(sub)
            total += compute_spread_from_distance_matrix(D, t=t)
    return float(total)


def kernel_to_distance(K: np.ndarray) -> np.ndarray:
    """Convert similarity/kernel matrix K to dissimilarity D = -K + max(K), matching Appendix D.2.1."""
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.ndim != 2 or K_arr.shape[0] != K_arr.shape[1]:
        raise ValueError(f"Kernel matrix must be square 2D, got shape {K_arr.shape}")
    D = -K_arr + float(np.max(K_arr))
    return D


def resample_silhouette(
    X: np.ndarray,
    labels: np.ndarray | list[int],
    n_resamples: int = 100,
    fraction: float = 0.5,
    precomputed: bool = False,
) -> tuple[float, float, list[float]]:
    """Compute silhouette mean & std over half-dataset random resamples (seeds 0..n_resamples-1)."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(labels)
    n = len(y_arr)
    sample_size = int(n * fraction)
    scores: list[float] = []
    for i in range(n_resamples):
        rng = np.random.RandomState(i)
        idx = rng.choice(n, size=sample_size, replace=False)
        if precomputed:
            sub_X = X_arr[np.ix_(idx, idx)]
            sc = float(silhouette_score(sub_X, y_arr[idx], metric="precomputed"))
        else:
            sc = float(silhouette_score(X_arr[idx], y_arr[idx], metric="euclidean"))
        scores.append(sc)
    return float(np.mean(scores)), float(np.std(scores)), scores


def compare_value(
    obs_mean: float | None,
    obs_std: float | None,
    paper_mean: float | None,
    paper_std: float | None,
) -> dict[str, float | None]:
    """Compute absolute difference and difference in combined-std units."""
    if obs_mean is None or paper_mean is None or math.isnan(obs_mean) or math.isnan(paper_mean):
        return {"abs_diff": None, "combined_std": None, "z_diff": None}
    abs_diff = float(obs_mean - paper_mean)
    if obs_std is not None and paper_std is not None and not (math.isnan(obs_std) or math.isnan(paper_std)):
        comb = math.sqrt(float(obs_std) ** 2 + float(paper_std) ** 2)
        z = abs_diff / comb if comb > 0 else None
    else:
        comb, z = None, None
    return {"abs_diff": abs_diff, "combined_std": comb, "z_diff": z}


def evaluate_claim_falsification(
    div_silh_mean: float,
    div_silh_std: float,
    best_baseline_name: str,
    best_baseline_silh_mean: float,
    best_baseline_silh_std: float,
    min_silhouette: float = 0.35,
) -> dict[str, Any]:
    """Evaluate the official claim card falsification criterion on a single dataset run.

    Official falsification rule:
    - Falsified if div_silh_mean < 0.35, OR
    - div_silh_mean is not above best_baseline_silh_mean by more than the resample std.
      We evaluate both conservative margins: > div_silh_std, > best_baseline_silh_std,
      and > max(div_silh_std, best_baseline_silh_std) as well as > sqrt(s1^2 + s2^2).
    """
    margin = float(div_silh_mean - best_baseline_silh_mean)
    above_floor = div_silh_mean >= min_silhouette
    above_div_std = margin > div_silh_std
    above_base_std = margin > best_baseline_silh_std
    above_max_std = margin > max(div_silh_std, best_baseline_silh_std)
    combined_std = math.sqrt(div_silh_std ** 2 + best_baseline_silh_std ** 2)
    above_combined_std = margin > combined_std
    passes_all = bool(above_floor and above_max_std and above_combined_std)
    return {
        "div_silh_mean": float(div_silh_mean),
        "div_silh_std": float(div_silh_std),
        "best_baseline_name": best_baseline_name,
        "best_baseline_silh_mean": float(best_baseline_silh_mean),
        "best_baseline_silh_std": float(best_baseline_silh_std),
        "margin": margin,
        "min_silhouette_threshold": min_silhouette,
        "passes_min_silhouette": above_floor,
        "passes_margin_gt_div_std": above_div_std,
        "passes_margin_gt_baseline_std": above_base_std,
        "passes_margin_gt_max_std": above_max_std,
        "passes_margin_gt_combined_std": above_combined_std,
        "passes_claim": passes_all,
    }
