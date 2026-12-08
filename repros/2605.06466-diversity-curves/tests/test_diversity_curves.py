"""Focused automated tests for Diversity Curves (arXiv:2605.06466) math, invariants, and diagnostics."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest
from magnipy.magnitude.distances import get_dist

from diversity_curves.clustering_performance import (
    compute_clustering_scores_resample,
    compute_silhouette_score_resamples,
)
from diversity_curves.coarsen import get_upsample_nodes, upsample_graph
from diversity_curves.diversity import compute_magnitude_graph
from diversity_curves.process import get_funs_df, get_mag_graphs
from diversity_curves.utils import make_splits
from scripts.metrics import (
    compute_graph_shortest_path_spread,
    evaluate_claim_falsification,
    kernel_to_distance,
    resample_silhouette,
)
from scripts.run_diagnostics import make_splits_fixed
from scripts.scrub_trace import scrub_json_obj


def _house_graph() -> nx.Graph:
    # 5-node house graph from Appendix C.5 / Figure S.1
    return nx.house_graph()


def _twin_5node_graph() -> nx.Graph:
    # G_A from Appendix C.5 / Figure S.1: 5 nodes with 2 degree-3 nodes and 3 degree-2 nodes
    # where all 1-edge contractions yield the diamond graph (K_4 - e): K_{2,3}
    G = nx.complete_bipartite_graph(2, 3)
    return G


def test_spread_analytical_appendix_c_values():
    """Verify independent spread Eq. (1) matches exact closed-form values in Paper Appendix C."""
    # Single node -> 1.0
    assert compute_graph_shortest_path_spread(nx.empty_graph(1)) == pytest.approx(1.0, abs=1e-12)

    # Empty graph on c isolated nodes -> c (Theorem 2)
    for c in [2, 3, 5]:
        assert compute_graph_shortest_path_spread(nx.empty_graph(c)) == pytest.approx(float(c), abs=1e-12)

    # c+1 nodes with exactly 1 edge -> c - 1 + 2 / (1 + exp(-1)) (Theorem 2 proof)
    G = nx.empty_graph(4)
    G.add_edge(0, 1)
    expected_c_plus_1 = 2.0 + 2.0 / (1.0 + math.exp(-1.0))
    assert compute_graph_shortest_path_spread(G) == pytest.approx(expected_c_plus_1, abs=1e-12)

    # Proposition 2: C_6 vs C_3 disjoint union C_3
    c6 = nx.cycle_graph(6)
    c3_u_c3 = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    exp_c6 = 6.0 / (1.0 + 2 * math.exp(-1) + 2 * math.exp(-2) + math.exp(-3))
    exp_c3u = 6.0 / (1.0 + 2 * math.exp(-1))
    assert compute_graph_shortest_path_spread(c6) == pytest.approx(exp_c6, abs=1e-12)
    assert compute_graph_shortest_path_spread(c3_u_c3) == pytest.approx(exp_c3u, abs=1e-12)

    # Theorem 3: K_{2,3} and house graph have identical spread ≈ 2.3880
    exp_house = (
        2.0 / (1.0 + 3 * math.exp(-1) + math.exp(-2))
        + 3.0 / (1.0 + 2 * math.exp(-1) + 2 * math.exp(-2))
    )
    assert compute_graph_shortest_path_spread(_house_graph()) == pytest.approx(exp_house, abs=1e-12)
    assert compute_graph_shortest_path_spread(_twin_5node_graph()) == pytest.approx(exp_house, abs=1e-12)


def test_upstream_magnipy_matches_independent_spread():
    """Verify upstream `diversity_curves` + `magnipy` spread agrees with Eq. (1) to < 1e-10."""
    def dist_fn(G):
        return get_dist(G=G, X=None, X2=None, metric="shortest_path_distance", mode="structure")

    for G in [nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)), _house_graph()]:
        up_val, _ = compute_magnitude_graph(G, dist_fn, ts=[1], method="spread", get_weights=False)
        ref_val = compute_graph_shortest_path_spread(G, t=1.0)
        assert float(up_val[0]) == pytest.approx(ref_val, abs=1e-10)


def test_upsampling_and_diversity_curve_interpolation_invariants():
    """Verify node upsampling counts, cardinality coverage, and disconnected interpolation."""
    G = nx.disjoint_union(nx.path_graph(3), nx.path_graph(3))  # 6 nodes, 2 connected components
    nx.set_node_attributes(G, 1, name="feature")

    # Upsampling balanced counts: 6 -> 15 adds 9 nodes (1 full perm + 3 distinct nodes)
    np.random.seed(0)
    sampled = get_upsample_nodes(G, 15)
    assert len(sampled) == 9
    counts = {v: sampled.count(v) for v in G.nodes()}
    assert max(counts.values()) - min(counts.values()) <= 1
    G_up = upsample_graph(G, sampled, lables=[f"u{i}" for i in range(len(sampled))])
    assert G_up.number_of_nodes() == 15
    assert nx.number_connected_components(G_up) == 2

    # Full diversity curve across scales 1..10: index 1 == 1.0, index 2 == 2.0 (2 components)
    def dist_fn(G):
        return get_dist(G=G, X=None, X2=None, metric="shortest_path_distance", mode="structure")

    all_spreads, _ = get_mag_graphs([G], dist_fn, ts=[1], upsample_to=10, n_repeats=2)
    df = get_funs_df(all_spreads).interpolate(method="linear", axis="columns")
    assert list(df.columns) == list(range(1, 11))
    assert not df.isna().any().any()
    assert float(df.loc[0, 1]) == pytest.approx(1.0, abs=1e-12)
    assert float(df.loc[0, 2]) == pytest.approx(2.0, abs=1e-10)


def test_kernel_distance_and_resample_silhouette_match_upstream():
    """Verify kernel distance D = -K + max(K) and 100 half-dataset resample silhouette match upstream."""
    rng = np.random.RandomState(7)
    X = np.vstack([rng.randn(20, 4) + i * 3.0 for i in range(4)])
    y = np.repeat(np.arange(4), 20)

    # Euclidean resample silhouette
    ref_m, ref_s, _ = resample_silhouette(X, y, n_resamples=100, fraction=0.5, precomputed=False)
    up_means, up_stds = compute_clustering_scores_resample(X, y)
    assert ref_m == pytest.approx(float(up_means[0]), abs=1e-12)
    assert ref_s == pytest.approx(float(up_stds[0]), abs=1e-12)

    # Precomputed kernel-derived distance D = -K + max(K)
    K = X @ X.T
    K = K / np.sqrt(np.outer(np.diag(K), np.diag(K)))  # normalized PSD similarity with diag=1
    D = kernel_to_distance(K)
    assert np.allclose(np.diag(D), 0.0, atol=1e-12)
    assert np.all(D >= -1e-12)
    ref_km, ref_ks, _ = resample_silhouette(np.maximum(D, 0.0), y, n_resamples=100, fraction=0.5, precomputed=True)
    up_km, up_ks = compute_silhouette_score_resamples(np.maximum(D, 0.0), y, n_resamples=100)
    assert ref_km == pytest.approx(float(up_km), abs=1e-12)
    assert ref_ks == pytest.approx(float(up_ks), abs=1e-12)


def test_upstream_make_splits_leakage_vs_fixed():
    """Confirm unmodified upstream `make_splits` leaks test indices into train when groups != None, while fixed does not."""
    y = np.repeat(np.arange(4), 60)
    groups = np.tile(np.repeat(np.arange(10, 30), 3), 4)
    all_idxs = np.arange(240)

    up_splits = make_splits(all_idxs, y, outer_k=10, inner_k=None, holdout_test_size=0.1, seed=42, stratify=True, groups=groups)
    up_overlaps = [len(set(tr.tolist()).intersection(set(te.tolist()))) for tr, _, te in up_splits]
    assert sum(up_overlaps) > 0, "Expected upstream GroupShuffleSplit positional-index bug to cause train/test overlap"

    fx_splits = make_splits_fixed(all_idxs, y, outer_k=10, holdout_test_size=0.1, seed=42, groups=groups)
    fx_overlaps = [len(set(tr.tolist()).intersection(set(te.tolist()))) for tr, _, te in fx_splits]
    assert sum(fx_overlaps) == 0
    for tr, va, te in fx_splits:
        assert set(tr.tolist()).isdisjoint(set(te.tolist()))
        assert set(va.tolist()).isdisjoint(set(te.tolist()))
        assert set(groups[tr]).isdisjoint(set(groups[te]))


def test_falsification_evaluator_boundaries():
    """Check official falsification threshold boundary logic (floor 0.35 and margin > std)."""
    ok = evaluate_claim_falsification(0.423, 0.034, "Kernel Shortest Path", 0.284, 0.044)
    assert ok["passes_claim"] is True

    below_floor = evaluate_claim_falsification(0.349, 0.020, "Kernel Shortest Path", 0.200, 0.020)
    assert below_floor["passes_min_silhouette"] is False
    assert below_floor["passes_claim"] is False

    narrow_margin = evaluate_claim_falsification(0.360, 0.030, "Kernel Shortest Path", 0.340, 0.030)
    assert narrow_margin["passes_min_silhouette"] is True
    assert narrow_margin["passes_margin_gt_max_std"] is False
    assert narrow_margin["passes_claim"] is False


def test_scrub_trace_removes_paths_emails_tokens_and_handles():
    """Verify trace scrubber removes Windows/Unix/URI home paths, emails, tokens, and extra terms."""
    u = "Alice123"
    sample = {
        "path_win": "C:" + "\\Users\\" + u + "\\p\\neurips\\repros\\file.py",
        "path_fwd": "C:" + "/Users/" + u + "/AppData/Local/Temp/out.txt",
        "uri": "file:///" + "c%3A/Users/" + u + "/p/neurips/chat.json",
        "unix": "/" + "home/" + u.lower() + "/work",
        "nested": [
            {
                "mail": "alice" + "@" + "example.com",
                "tok": "hf_" + ("a" * 24),
                "user": u.lower(),
            }
        ],
    }
    cleaned = scrub_json_obj(sample, extra_terms=[u])
    assert cleaned["path_win"] == "<WORKSPACE>\\repros\\file.py"
    assert cleaned["path_fwd"] == "<HOME>/AppData/Local/Temp/out.txt"
    assert cleaned["uri"] == "file:///<WORKSPACE>/chat.json"
    assert cleaned["unix"] == "<HOME>/work"
    assert cleaned["nested"][0]["mail"] == "<REDACTED_EMAIL>"
    assert cleaned["nested"][0]["tok"] == "<REDACTED_TOKEN>"
    assert cleaned["nested"][0]["user"] == "<REDACTED_USER>"

