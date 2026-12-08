"""Run unmodified upstream `simulations.sim_distributions` inside Docker and capture metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np

from diversity_curves.simulate import simulate_graphs_kwargs

WORKSPACE = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = Path(os.environ.get("UPSTREAM_DIR", "/opt/upstream/diversity_curves"))


def capture_hardware_manifest(output_path: Path) -> dict:
    """Record container OS, CPU, memory, Python version, upstream SHAs, and pip freeze."""
    pip_freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    ).splitlines()

    upstream_sha = None
    if (UPSTREAM_DIR / ".git").exists():
        upstream_sha = subprocess.check_output(
            ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], text=True
        ).strip()

    cpu_model = platform.processor() or "unknown"
    mem_bytes = None
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mem_bytes = kb * 1024
                break

    manifest = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "mem_total_bytes": mem_bytes,
        "upstream_repo": "https://github.com/aidos-lab/diversity_curves",
        "upstream_commit_checked_out": upstream_sha,
        "pip_freeze": pip_freeze,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def fingerprint_upstream_dataset(n_low: int, n_high: int, n_steps: int, n_graphs: int) -> dict:
    """Re-invoke upstream `simulate_graphs_kwargs` with exact defaults to record dataset stats & SHA-256."""
    model_params = {
        "ER": {"ER_probs": [0.75], "ER_nps": None},
        "RPG": {"RPG_probs": [[0.9, 0.1]], "RPG_props": [1 / 3, 1 / 3]},
        "SBM": {"SBM_probs": [0.8, 0.05], "SBM_blocks": [[1 / 4, 1 / 4, 1 / 4]]},
        "RG": {"RG_probs": [0.25]},
    }
    noderange = range(n_low, n_high, n_steps)
    hasher = hashlib.sha256()
    per_model = {}
    total_graphs = 0

    for model, kwargs in model_params.items():
        G_nx_model, _, _, _, n_nodes_model = simulate_graphs_kwargs(
            model=model, n_graphs=n_graphs, nodes_range=noderange, **kwargs
        )
        edges_counts = []
        cc_counts = []
        for g in G_nx_model:
            nodes_sorted = sorted(g.nodes())
            edges_sorted = sorted((min(u, v), max(u, v)) for u, v in g.edges())
            hasher.update(f"{model}:{len(nodes_sorted)}:{edges_sorted}\n".encode("utf-8"))
            edges_counts.append(g.number_of_edges())
            cc_counts.append(nx.number_connected_components(g))
        total_graphs += len(G_nx_model)
        per_model[model] = {
            "count": len(G_nx_model),
            "min_nodes": int(min(n_nodes_model)),
            "max_nodes": int(max(n_nodes_model)),
            "mean_edges": float(np.mean(edges_counts)),
            "mean_connected_components": float(np.mean(cc_counts)),
            "disconnected_count": int(sum(1 for c in cc_counts if c > 1)),
        }

    return {
        "n_low": n_low,
        "n_high": n_high,
        "n_steps": n_steps,
        "n_graphs_per_size": n_graphs,
        "total_graphs": total_graphs,
        "dataset_sha256": hasher.hexdigest(),
        "per_model": per_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unmodified upstream Table 1 / Table S.1 script")
    parser.add_argument("--profile", choices=["smoke", "primary"], required=True)
    args = parser.parse_args()

    cfg = json.loads((WORKSPACE / "configs" / "experiments.json").read_text(encoding="utf-8"))
    prof = cfg["profiles"][args.profile]
    n_low, n_high = prof["nrange"]
    n_steps = prof["nsteps"]
    n_graphs = prof["ngraphs"]

    # Always capture hardware & environment manifest
    manifest = capture_hardware_manifest(WORKSPACE / "env" / "hardware_manifest.json")
    print(f"Captured hardware manifest: Python {manifest['python_version']}, upstream SHA {manifest['upstream_commit_checked_out']}")

    out_dir = WORKSPACE / "artifacts" / args.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    # Upstream sim_distributions.py concatenates `results_dir + "divcurves_pca_..."`, requiring trailing slash
    out_dir_arg = str(out_dir).rstrip("/") + "/"

    ds_summary = fingerprint_upstream_dataset(n_low, n_high, n_steps, n_graphs)
    (out_dir / "dataset_summary.json").write_text(json.dumps(ds_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Dataset summary ({args.profile}): {ds_summary['total_graphs']} graphs, SHA-256={ds_summary['dataset_sha256'][:16]}...")

    cmd = [
        sys.executable,
        "-m",
        "simulations.sim_distributions",
        "--output_dir",
        out_dir_arg,
        "--ngraphs",
        str(n_graphs),
        "--nrange",
        str(n_low),
        str(n_high),
        "--nsteps",
        str(n_steps),
    ]
    print("Executing unmodified upstream command:", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(UPSTREAM_DIR), check=False)
    elapsed = time.perf_counter() - t0
    print(f"Upstream sim_distributions exited with code {proc.returncode} in {elapsed:.2f}s")

    meta = {
        "profile": args.profile,
        "command": " ".join(cmd),
        "cwd": str(UPSTREAM_DIR),
        "returncode": proc.returncode,
        "elapsed_seconds": round(elapsed, 3),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out_dir.relative_to(WORKSPACE)),
        "dataset_sha256": ds_summary["dataset_sha256"],
        "total_graphs": ds_summary["total_graphs"],
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
