"""Sensitivity & diagnostic experiments for arXiv:2605.06466 (Table 1).

1. Multi-seed regenerated dataset falsification check (10 independent seeds, 240 graphs each,
   exact paper parameters) across Diversity Curves and all 7 Table 1 baselines.
2. CV train/test index-leakage diagnostic for upstream `diversity_curves.utils.make_splits`
   comparing unmodified upstream splits vs. leakage-fixed splits on the primary 240-graph dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import toper
from grakel import GraphKernel, graph_from_networkx
from karateclub import FeatherGraph, NetLSD
from magnipy.magnitude.distances import get_dist
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from diversity_curves.baselines.ph import obtain_input_from_graphs
from diversity_curves.baselines.spectral_zoo import est_moment
from diversity_curves.classifiers import knn_classifier
from diversity_curves.clustering_performance import (
    compute_clustering_scores_resample,
    compute_silhouette_score_resamples,
)
from diversity_curves.process import get_funs_df, get_mag_graphs
from diversity_curves.simulate import simulate_graphs_kwargs
from diversity_curves.utils import make_splits
from scripts.metrics import evaluate_claim_falsification

WORKSPACE = Path(__file__).resolve().parent.parent


def generate_dataset_with_seed(
    seed: int,
    n_low: int = 10,
    n_high: int = 30,
    n_steps: int = 1,
    n_graphs: int = 3,
) -> tuple[list[nx.Graph], list, list[int], list[int], str]:
    """Generate a fresh 240-graph dataset (ER, RPG, SBM, RG) controlled by `seed`.

    Unlike upstream `simulate_graphs_kwargs` (which resets seeds to 43/314 for every model),
    this uses distinct RNG streams derived from `seed` so each seed produces a genuinely
    independent regenerated dataset with the exact paper distribution parameters.
    """
    np.random.seed(seed * 997 + 13)
    random.seed(seed * 1009 + 17)

    G_nx: list[nx.Graph] = []
    Gs: list = []
    n_nodes: list[int] = []
    y: list[int] = []
    hasher = hashlib.sha256()
    noderange = range(n_low, n_high, n_steps)

    model_order = ["ER", "RPG", "SBM", "RG"]
    for i_m, model in enumerate(model_order):
        for j in noderange:
            for _ in range(n_graphs):
                if model == "ER":
                    g = nx.erdos_renyi_graph(n=j, p=0.75)
                elif model == "RPG":
                    sizes = [int(np.floor(j * (1 / 3))), int(np.floor(j * (1 / 3)))]
                    sizes.append(j - sum(sizes))
                    g = nx.random_partition_graph(sizes=sizes, p_in=0.9, p_out=0.1)
                elif model == "SBM":
                    sizes = [int(np.floor(j * 0.25)) for _ in range(3)]
                    sizes.append(j - sum(sizes))
                    probs = np.diag([0.8] * 4)
                    probs[probs == 0] = 0.05
                    g = nx.stochastic_block_model(sizes, probs.tolist())
                elif model == "RG":
                    g = nx.random_geometric_graph(n=j, radius=0.25)
                else:
                    raise ValueError(model)

                nx.set_node_attributes(g, 1, name="feature")
                G_nx.append(g)
                Gs.append(next(graph_from_networkx([g], as_Graph=True, node_labels_tag="feature")))
                n_nodes.append(g.number_of_nodes())
                y.append(i_m)
                edges_sorted = sorted((min(u, v), max(u, v)) for u, v in g.edges())
                hasher.update(f"{model}:{j}:{edges_sorted}\n".encode("utf-8"))

    return G_nx, Gs, n_nodes, y, hasher.hexdigest()


def generate_upstream_default_dataset() -> tuple[list[nx.Graph], list, list[int], list[int]]:
    """Regenerate the exact upstream `sim_distributions.py` 240-graph dataset."""
    np.random.seed(43)
    random.seed(314)
    model_params = {
        "ER": {"ER_probs": [0.75], "ER_nps": None},
        "RPG": {"RPG_probs": [[0.9, 0.1]], "RPG_props": [1 / 3, 1 / 3]},
        "SBM": {"SBM_probs": [0.8, 0.05], "SBM_blocks": [[1 / 4, 1 / 4, 1 / 4]]},
        "RG": {"RG_probs": [0.25]},
    }
    G_nx, Gs, n_nodes, y = [], [], [], []
    for i_m, (model, kwargs) in enumerate(model_params.items()):
        gm, gsm, _, _, nnm = simulate_graphs_kwargs(
            model=model, n_graphs=3, nodes_range=range(10, 30, 1), **kwargs
        )
        G_nx.extend(gm)
        Gs.extend(gsm)
        n_nodes.extend(nnm)
        y.extend([i_m] * len(gm))
    return G_nx, Gs, n_nodes, y


def compute_table1_representations(
    G_nx: list[nx.Graph],
    Gs: list,
    n_nodes: list[int],
    rng_seed: int = 314,
) -> dict[str, tuple[np.ndarray, bool]]:
    """Compute feature vectors or precomputed distance matrices for all 8 Table 1 methods.

    Returns dict[method_key -> (matrix, is_precomputed_distance)].
    """
    reps: dict[str, tuple[np.ndarray, bool]] = {}
    upsample_to = max(n_nodes)

    # 1. Diversity Curves (Shortest Path)
    def dist_fn(G):
        return get_dist(G=G, X=None, X2=None, metric="shortest_path_distance", mode="structure")

    all_spreads, _ = get_mag_graphs(
        [g.copy() for g in G_nx],
        dist_fn,
        ts=[1],
        upsample_to=upsample_to,
        downsample_to=None,
        n_repeats=3,
    )
    mag_funs = get_funs_df(all_spreads).interpolate(method="linear", axis="columns")
    reps["divcurves_shortest_path_distance"] = (np.array(mag_funs, dtype=np.float64), False)

    # 2. NetLSD & FEATHER
    for key, est in [
        ("graph_embedding_netLSD", NetLSD()),
        ("graph_embedding_feathergraph", FeatherGraph()),
    ]:
        est.fit([g.copy() for g in G_nx])
        reps[key] = (np.array(est.get_embedding(), dtype=np.float64), False)

    # 3. Kernels (WL Optimal Assignment & Shortest Path)
    for k_name in ["weisfeiler_lehman_optimal_assignment", "shortest_path"]:
        gk = GraphKernel(kernel=[{"name": k_name}], normalize=True)
        K = gk.fit_transform(Gs)
        D = -K + K.max()
        reps[f"kernel_{k_name}"] = (np.array(D, dtype=np.float64), True)

    # 4. TopER All Filtrations (concatenated sublevel filtrations)
    all_sub = []
    for filt in ["degree", "popularity", "fricci", "oricci", "closeness"]:
        F = toper.main([g.copy() for g in G_nx], [filt])
        fk = "forricci" if filt == "fricci" else ("olricci" if filt == "oricci" else filt)
        arr = np.array(F[f"{fk}_sub"], dtype=np.float64)
        if not np.isnan(arr).any():
            all_sub.append(arr)
    reps["toper_all_sub"] = (np.concatenate(all_sub, axis=1), False)

    # 5. SpectralZoo
    random.seed(rng_seed)
    moments = np.array([est_moment(g, 10000, 4) for g in G_nx], dtype=np.float64)
    moments = moments[:, ~np.all(moments == 0, axis=0)]
    reps["spectral_zoo"] = (moments, False)

    # 6. PH Vietoris-Rips
    arr_ph = obtain_input_from_graphs([g.copy() for g in G_nx], filtration_fn_name="vietoris_rips", k=2)
    reps["persistent_homology_vietoris_rips"] = (np.array(arr_ph, dtype=np.float64), False)

    return reps


def make_splits_fixed(
    all_idxs: np.ndarray,
    targets: np.ndarray,
    outer_k: int = 10,
    holdout_test_size: float = 0.1,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Leakage-fixed version of upstream `make_splits` indexing into `train_ok_split`."""
    outer_kfold = StratifiedGroupKFold(n_splits=outer_k, shuffle=True)
    np.random.seed(seed)
    indices = []
    for train_ok_split, test_ok_split in outer_kfold.split(X=all_idxs, y=targets, groups=groups):
        train_ok_targets = targets[train_ok_split]
        train_ok_groups = groups[train_ok_split]
        inner_split = GroupShuffleSplit(n_splits=1, test_size=holdout_test_size)
        train_i_pos, val_i_pos = next(inner_split.split(train_ok_split, train_ok_targets, groups=train_ok_groups))
        # Map inner positional indices back to original graph indices
        idx_tr = train_ok_split[train_i_pos]
        idx_va = train_ok_split[val_i_pos]
        idx_te = all_idxs[test_ok_split]
        indices.append((idx_tr, idx_va, idx_te))
    return indices


def eval_knn_from_splits(X: np.ndarray, y: np.ndarray, splits, precomputed: bool, k: int = 5) -> tuple[float, float]:
    accs = []
    for idx_tr, _, idx_te in splits:
        if precomputed:
            X_tr = X[np.ix_(idx_tr, idx_tr)]
            X_te = X[np.ix_(idx_te, idx_tr)]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)), metric="precomputed")
        else:
            X_tr = X[idx_tr]
            X_te = X[idx_te]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)))
        clf.fit(X_tr, y[idx_tr])
        accs.append(float(accuracy_score(y[idx_te], clf.predict(X_te))))
    return float(np.mean(accs)), float(np.std(accs))


def run_multiseed_sensitivity(seeds: list[int]) -> pd.DataFrame:
    """Evaluate all 8 Table 1 methods across `seeds` independently regenerated 240-graph datasets."""
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        G_nx, Gs, n_nodes, y, ds_sha = generate_dataset_with_seed(seed=s)
        reps = compute_table1_representations(G_nx, Gs, n_nodes, rng_seed=314 + s)

        seed_silhs = {}
        for key, (mat, is_precomp) in reps.items():
            if is_precomp:
                silh_m, silh_s = compute_silhouette_score_resamples(mat, y)
            else:
                means, stds = compute_clustering_scores_resample(mat, y)
                silh_m, silh_s = float(means[0]), float(stds[0])
            seed_silhs[key] = (silh_m, silh_s)

        div_m, div_s = seed_silhs["divcurves_shortest_path_distance"]
        baseline_keys = [k for k in seed_silhs if k != "divcurves_shortest_path_distance"]
        best_base_key = max(baseline_keys, key=lambda k: seed_silhs[k][0])
        best_base_m, best_base_s = seed_silhs[best_base_key]
        fals_check = evaluate_claim_falsification(
            div_m, div_s, best_base_key, best_base_m, best_base_s
        )
        elapsed = time.perf_counter() - t0

        row = {
            "seed": s,
            "dataset_sha256": ds_sha[:16],
            "elapsed_sec": round(elapsed, 2),
            "best_baseline": best_base_key,
            "best_baseline_silh_mean": best_base_m,
            "best_baseline_silh_std": best_base_s,
            "div_minus_best_baseline": fals_check["margin"],
            "passes_min_035": fals_check["passes_min_silhouette"],
            "passes_gt_max_std": fals_check["passes_margin_gt_max_std"],
            "passes_gt_combined_std": fals_check["passes_margin_gt_combined_std"],
            "passes_claim": fals_check["passes_claim"],
        }
        for key, (m, sd) in seed_silhs.items():
            row[f"{key}__silh_mean"] = m
            row[f"{key}__silh_std"] = sd
        rows.append(row)
        print(
            f"[Seed {s}] DivCurves={div_m:.3f}±{div_s:.3f} vs BestBaseline({best_base_key})="
            f"{best_base_m:.3f}±{best_base_s:.3f} | margin={fals_check['margin']:.3f} | "
            f"passes={fals_check['passes_claim']} ({elapsed:.1f}s)"
        )

    return pd.DataFrame(rows)


def run_make_splits_diagnostic() -> tuple[pd.DataFrame, dict]:
    """Compare unmodified upstream `make_splits` vs. leakage-fixed CV on primary 240-graph dataset."""
    G_nx, Gs, n_nodes, y_list = generate_upstream_default_dataset()
    y = np.asarray(y_list)
    groups = np.asarray(n_nodes)
    all_idxs = np.arange(len(y))

    upstream_splits = make_splits(
        all_idxs, y, outer_k=10, inner_k=None, holdout_test_size=0.1, seed=42, stratify=True, groups=groups
    )
    fixed_splits = make_splits_fixed(
        all_idxs, y, outer_k=10, holdout_test_size=0.1, seed=42, groups=groups
    )
    # Also evaluate standard 10-fold outer StratifiedGroupKFold (using all 9 training folds, no unused val holdout)
    np.random.seed(42)
    outer_only_splits = [
        (tr, np.array([], dtype=int), te)
        for tr, te in StratifiedGroupKFold(n_splits=10, shuffle=True).split(all_idxs, y, groups)
    ]

    leakage_stats = []
    for fold, (idx_tr, idx_va, idx_te) in enumerate(upstream_splits):
        overlap = sorted(set(idx_tr.tolist()).intersection(set(idx_te.tolist())))
        tail_missing = int(sum(1 for i in range(216, 240) if i not in set(idx_tr.tolist()) and i not in set(idx_va.tolist())))
        leakage_stats.append({
            "fold": fold,
            "n_train": int(len(idx_tr)),
            "n_test": int(len(idx_te)),
            "train_test_overlap_count": len(overlap),
            "test_fraction_leaked_into_train": round(len(overlap) / len(idx_te), 4),
            "indices_216_to_239_absent_from_train_val": tail_missing,
        })

    fixed_overlaps = [
        len(set(tr.tolist()).intersection(set(te.tolist()))) for tr, _, te in fixed_splits
    ]
    leakage_summary = {
        "upstream_mean_overlap_per_fold": float(np.mean([r["train_test_overlap_count"] for r in leakage_stats])),
        "upstream_mean_test_fraction_leaked": float(np.mean([r["test_fraction_leaked_into_train"] for r in leakage_stats])),
        "upstream_total_leaked_test_instances_across_10_folds": int(sum(r["train_test_overlap_count"] for r in leakage_stats)),
        "fixed_total_leaked_test_instances_across_10_folds": int(sum(fixed_overlaps)),
        "per_fold": leakage_stats,
    }

    reps = compute_table1_representations(G_nx, Gs, n_nodes, rng_seed=314)
    rows = []
    for key, (mat, is_precomp) in reps.items():
        up_accs = knn_classifier(mat, y, precomputed=is_precomp, groups=groups)
        up_m, up_s = float(np.mean(up_accs)), float(np.std(up_accs))
        fx_m, fx_s = eval_knn_from_splits(mat, y, fixed_splits, precomputed=is_precomp)
        oo_m, oo_s = eval_knn_from_splits(mat, y, outer_only_splits, precomputed=is_precomp)
        rows.append({
            "method_key": key,
            "upstream_leaked_acc_mean": up_m,
            "upstream_leaked_acc_std": up_s,
            "fixed_inner_split_acc_mean": fx_m,
            "fixed_inner_split_acc_std": fx_s,
            "clean_10fold_outer_acc_mean": oo_m,
            "clean_10fold_outer_acc_std": oo_s,
            "delta_fixed_minus_upstream": fx_m - up_m,
            "delta_outer_minus_upstream": oo_m - up_m,
        })
        print(
            f"[CV Audit] {key}: upstream(leaked)={up_m:.3f}±{up_s:.3f} | "
            f"fixed={fx_m:.3f}±{fx_s:.3f} | clean10fold={oo_m:.3f}±{oo_s:.3f}"
        )

    return pd.DataFrame(rows), leakage_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed falsification and CV leakage diagnostics")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = json.loads((WORKSPACE / "configs" / "experiments.json").read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds is not None else cfg["profiles"]["sensitivity"]["dataset_seeds"]

    results_dir = WORKSPACE / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Diagnostic 1: Multi-seed regenerated datasets (seeds={seeds}) ===")
    df_multi = run_multiseed_sensitivity(seeds)
    df_multi.to_csv(results_dir / "sensitivity_multiseed.csv", index=False)

    print("\n=== Diagnostic 2: Upstream `make_splits` CV leakage audit ===")
    df_leak, leak_summary = run_make_splits_diagnostic()
    df_leak.to_csv(results_dir / "make_splits_diagnostic.csv", index=False)
    (results_dir / "make_splits_leakage_summary.json").write_text(
        json.dumps(leak_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Leakage summary: upstream leaked {leak_summary['upstream_total_leaked_test_instances_across_10_folds']}/240 "
        f"test evaluations ({100*leak_summary['upstream_mean_test_fraction_leaked']:.1f}% mean per fold) vs "
        f"{leak_summary['fixed_total_leaked_test_instances_across_10_folds']}/240 fixed."
    )


if __name__ == "__main__":
    main()
