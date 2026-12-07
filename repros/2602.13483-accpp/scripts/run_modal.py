"""Modal cloud runner for reproducing ACC++ (arXiv:2602.13483) Table 1 & Figure 23.

Runs the authors' pinned official repositories inside two isolated Python 3.10.17
Linux containers on Modal with full FP32 precision (NVIDIA_TF32_OVERRIDE=0):
  - ACC++: gaabrielfranco/finding-interpretable-circuits@f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559
  - ACC:   gaabrielfranco/pinpointing-attention-causal-communication@2a33ff5a878d03cec5efa4986f9db706d397091b

Usage:
    modal run scripts/run_modal.py --profile smoke
    modal run scripts/run_modal.py --profile partial
    modal run scripts/run_modal.py --profile non_gemma
    modal run scripts/run_modal.py --profile gemma
    modal run scripts/run_modal.py --profile full
    modal run scripts/run_modal.py --profile summary
"""

from __future__ import annotations

import glob
import json
import math
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

ACCPP_REPO = "https://github.com/gaabrielfranco/finding-interpretable-circuits.git"
ACCPP_COMMIT = "f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559"

ACC_REPO = "https://github.com/gaabrielfranco/pinpointing-attention-causal-communication.git"
ACC_COMMIT = "2a33ff5a878d03cec5efa4986f9db706d397091b"

APP_NAME = "accpp-repro-2602-13483"
VOL_NAME = "accpp-repro-2602-13483-vol"
HF_SECRET_NAME = "huggingface-secret"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# ---------------------------------------------------------------------------
# Isolated pinned container images (Python 3.10.17, NVIDIA_TF32_OVERRIDE=0)
# ---------------------------------------------------------------------------

accpp_image = (
    modal.Image.debian_slim(python_version="3.10.17")
    .apt_install("git")
    .run_commands(
        f"git clone {ACCPP_REPO} /opt/accpp",
        f"cd /opt/accpp && git checkout {ACCPP_COMMIT}",
        "pip install --no-cache-dir -r /opt/accpp/requirements.txt pyarrow==20.0.0",
        "pip install --no-cache-dir --no-deps -e /opt/accpp/lib/accpp_tracer",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "NVIDIA_TF32_OVERRIDE": "0",
        "PYTHONUNBUFFERED": "1",
    })
)

acc_image = (
    modal.Image.debian_slim(python_version="3.10.17")
    .apt_install("git")
    .run_commands(
        f"git clone {ACC_REPO} /opt/acc",
        f"cd /opt/acc && git checkout {ACC_COMMIT}",
        "grep -Ev '^(appnope|ipykernel|ipython|jedi|debugpy|jupyter|matplotlib-inline|nest-asyncio|parso|pexpect|pickleshare|prompt_toolkit|ptyprocess|pure_eval|pyzmq|stack_data|tornado|traitlets|wcwidth|comm|executing|asttokens|decorator|gitdb|GitPython|smmap|docker-pycreds|sentry-sdk|setproctitle|wandb|hf-xet)==' /opt/acc/requirements.txt > /tmp/acc_req.txt",
        "pip install --no-cache-dir -r /tmp/acc_req.txt",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "NVIDIA_TF32_OVERRIDE": "0",
        "PYTHONUNBUFFERED": "1",
    })
)


# ---------------------------------------------------------------------------
# Container-side helpers
# ---------------------------------------------------------------------------


def _capture_env_manifest(repo_dir: str, tag: str) -> dict[str, Any]:
    import torch
    import transformers
    import transformer_lens

    git_sha = subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True
    ).strip()
    pip_freeze = subprocess.check_output(["pip", "freeze"], text=True).splitlines()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    manifest = {
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_dir": repo_dir,
        "git_sha": git_sha,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "transformer_lens_version": getattr(transformer_lens, "__version__", "unknown"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "pip_freeze": pip_freeze,
    }
    manifest_dir = Path("/vol/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _run_logged_cmd(
    cmd: list[str],
    cwd: str,
    log_name: str,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    log_dir = Path("/vol/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{log_name}_{ts}.log"

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.time() - t0
    header = (
        f"# CMD: {' '.join(cmd)}\n"
        f"# CWD: {cwd}\n"
        f"# START_UTC: {ts}\n"
        f"# EXIT_CODE: {proc.returncode}\n"
        f"# ELAPSED_SEC: {elapsed:.2f}\n"
        f"{'=' * 72}\n"
    )
    log_path.write_text(header + proc.stdout, encoding="utf-8")
    vol.commit()
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "log_file": str(log_path.name),
        "tail": proc.stdout[-2500:],
    }


def _link_dir(target_on_vol: Path, link_path: Path) -> None:
    target_on_vol.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.is_dir():
        shutil.rmtree(link_path)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(target_on_vol), str(link_path))


def _ensure_accpp_links(run_namespace: str) -> Path:
    vol_data = Path(f"/vol/accpp/{run_namespace}/data")
    _link_dir(vol_data, Path("/opt/accpp/data"))
    return vol_data


def _ensure_acc_links(run_namespace: str) -> Path:
    base = Path(f"/vol/acc/{run_namespace}")
    for sub in [
        "traced_graphs",
        "combined_graphs",
        "combined_graphs_intervention",
        "circuit_comparison",
        "tracing_results",
    ]:
        _link_dir(base / sub, Path("/opt/acc") / sub)
    # Shared Omega SVD caches across namespaces
    _link_dir(Path("/vol/acc_omega/gemma-2-2b-omega"), Path("/opt/acc/gemma-2-2b-omega"))
    pythia_h5 = Path("/vol/acc_omega/matrices_pythia-160m.hdf5")
    pythia_link = Path("/opt/acc/matrices_pythia-160m.hdf5")
    if pythia_h5.exists():
        if pythia_link.is_symlink() or pythia_link.exists():
            pythia_link.unlink()
        os.symlink(str(pythia_h5), str(pythia_link))
    return base


# ---------------------------------------------------------------------------
# ACC++ Modal functions
# ---------------------------------------------------------------------------


def _do_accpp_trace(
    model_cli: str,
    model_short: str,
    task: str,
    n_prompts: int,
    seed: int,
    run_namespace: str,
    batch_size: int | None,
    force: bool,
) -> dict[str, Any]:
    vol.reload()
    _capture_env_manifest("/opt/accpp", f"accpp_{model_short}_{task}")
    vol_data = _ensure_accpp_links(run_namespace)
    out_dir = vol_data / "traced_graphs" / model_short / task
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*.graphml"))
    if existing and not force:
        return {
            "status": "skipped_existing",
            "method": "accpp",
            "model": model_short,
            "task": task,
            "n_graphml": len(existing),
        }
    if force:
        for f in existing:
            f.unlink()

    cmd = [
        "python",
        "experiments/trace.py",
        "-m", model_cli,
        "-t", task,
        "-n", str(n_prompts),
        "-s", str(seed),
        "-at", "dynamic",
        "-d", "cuda",
        "--label_mode", "roles",
        "-o", f"data/traced_graphs/{model_short}/{task}",
    ]
    if batch_size is not None:
        cmd.extend(["--batch_size", str(batch_size)])

    res = _run_logged_cmd(cmd, "/opt/accpp", f"accpp_trace_{run_namespace}_{model_short}_{task}")
    res["method"] = "accpp"
    res["model"] = model_short
    res["task"] = task
    res["n_graphml"] = len(list(out_dir.glob("*.graphml")))
    return res


@app.function(
    image=accpp_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_accpp_trace_small(
    model_cli: str,
    model_short: str,
    task: str,
    n_prompts: int,
    seed: int = 0,
    run_namespace: str = "main",
    batch_size: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    return _do_accpp_trace(model_cli, model_short, task, n_prompts, seed, run_namespace, batch_size, force)


@app.function(
    image=accpp_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_accpp_trace_gemma(
    task: str,
    n_prompts: int,
    seed: int = 0,
    run_namespace: str = "main",
    batch_size: int = 16,
    force: bool = False,
) -> dict[str, Any]:
    return _do_accpp_trace(
        "gemma-2-2b", "gemma-2-2b", task, n_prompts, seed, run_namespace, batch_size, force
    )


@app.function(
    image=accpp_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=7200,
    volumes={"/vol": vol},
)
def run_accpp_interventions_and_compare(
    model_cli: str,
    model_short: str,
    task: str,
    n_prompts: int,
    seed: int = 0,
    run_namespace: str = "main",
    thresholds: list[float] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    vol.reload()
    _capture_env_manifest("/opt/accpp", f"accpp_interv_{model_short}_{task}")
    vol_data = _ensure_accpp_links(run_namespace)
    thresholds = thresholds or [0.1, 0.2]

    steps: list[dict[str, Any]] = []

    # Step 2: unify graphs
    res = _run_logged_cmd(
        ["python", "experiments/unify_graphs.py", "-m", model_short, "-t", task, "-n", str(n_prompts), "--thresholds", "0.01"],
        "/opt/accpp",
        f"accpp_unify_{run_namespace}_{model_short}_{task}",
    )
    steps.append({"step": "unify", **res})
    if res["returncode"] != 0:
        return {"method": "accpp", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    # Step 3b: all-edge interventions (-ig)
    ig_path = vol_data / f"interventions_graph_{model_short}_{task}_n{n_prompts}_{seed}_combined_0.01.graphml"
    if not ig_path.exists() or force:
        res = _run_logged_cmd(
            ["python", "experiments/interventions.py", "-m", model_cli, "-t", task, "-n", str(n_prompts), "-s", str(seed), "-d", "cuda", "-ig"],
            "/opt/accpp",
            f"accpp_interv_ig_{run_namespace}_{model_short}_{task}",
        )
        steps.append({"step": "interventions_ig", **res})
        if res["returncode"] != 0:
            return {"method": "accpp", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}
    else:
        steps.append({"step": "interventions_ig", "status": "skipped_existing", "returncode": 0})

    # Step 4: prune intervention graphs
    res = _run_logged_cmd(
        ["python", "experiments/prune_intervention_graphs.py", "-m", model_short, "-t", task, "-n", str(n_prompts), "-s", str(seed)],
        "/opt/accpp",
        f"accpp_prune_{run_namespace}_{model_short}_{task}",
    )
    steps.append({"step": "prune", **res})
    if res["returncode"] != 0:
        return {"method": "accpp", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    # Step 5: circuit comparison across requested thresholds
    for th in thresholds:
        res = _run_logged_cmd(
            ["python", "experiments/circuit_comparison.py", "-m", model_short, "-t", task, "-th", str(th), "-i"],
            "/opt/accpp",
            f"accpp_cmp_{run_namespace}_{model_short}_{task}_th{th}",
        )
        steps.append({"step": f"compare_th{th}", **res})
        if res["returncode"] != 0:
            return {"method": "accpp", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    return {"method": "accpp", "model": model_short, "task": task, "returncode": 0, "steps": steps}


# ---------------------------------------------------------------------------
# Original ACC (NeurIPS 2025) Modal functions
# ---------------------------------------------------------------------------


@app.function(
    image=acc_image,
    cpu=8,
    memory=16384,
    timeout=3600,
    volumes={"/vol": vol},
)
def compute_acc_pythia_omega(force: bool = False) -> dict[str, Any]:
    vol.reload()
    out_dir = Path("/vol/acc_omega")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "matrices_pythia-160m.hdf5"
    if target.exists() and not force:
        return {"status": "skipped_existing", "file": str(target), "size_bytes": target.stat().st_size}

    _capture_env_manifest("/opt/acc", "acc_omega_pythia")
    # Running on CPU-only container avoids upstream missing .cpu() on model.b_K when CUDA is present
    res = _run_logged_cmd(
        ["python", "/opt/acc/compute_all_omega_svd_pythia.py"],
        str(out_dir),
        "acc_omega_pythia",
    )
    res["size_bytes"] = target.stat().st_size if target.exists() else 0
    return res


@app.function(
    image=acc_image,
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def compute_acc_gemma_omega_layer(layer: int, force: bool = False) -> dict[str, Any]:
    vol.reload()
    out_dir = Path("/vol/acc_omega/gemma-2-2b-omega")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"matrices_{layer}.hdf5"
    if target.exists() and target.stat().st_size > 1_000_000 and not force:
        return {"status": "skipped_existing", "layer": layer, "size_bytes": target.stat().st_size}
    if target.exists() and force:
        target.unlink()

    if layer == 0:
        _capture_env_manifest("/opt/acc", "acc_omega_gemma")
    res = _run_logged_cmd(
        ["python", "/opt/acc/compute_all_omega_svd_gemma.py", "-l", str(layer)],
        str(out_dir),
        f"acc_omega_gemma_l{layer:02d}",
    )
    res["layer"] = layer
    res["size_bytes"] = target.stat().st_size if target.exists() else 0
    return res


@app.function(
    image=acc_image,
    cpu=16,
    memory=32768,
    timeout=7200,
    volumes={"/vol": vol},
)
def run_acc_trace_small(
    model_cli: str,
    model_short: str,
    task: str,
    n_prompts: int,
    seed: int = 0,
    run_namespace: str = "main",
    force: bool = False,
) -> dict[str, Any]:
    vol.reload()
    _capture_env_manifest("/opt/acc", f"acc_{model_short}_{task}")
    base = _ensure_acc_links(run_namespace)
    out_dir = base / "traced_graphs" / model_short / task
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*.graphml"))
    if existing and not force:
        return {
            "status": "skipped_existing",
            "method": "acc",
            "model": model_short,
            "task": task,
            "n_graphml": len(existing),
        }
    if force:
        for f in existing:
            f.unlink()

    cmd = [
        "python",
        "tracing.py",
        "-m", model_cli,
        "-t", task,
        "-n", str(n_prompts),
        "-s", str(seed),
        "-d", "cpu",
    ]
    res = _run_logged_cmd(cmd, "/opt/acc", f"acc_trace_{run_namespace}_{model_short}_{task}")
    res["method"] = "acc"
    res["model"] = model_short
    res["task"] = task
    res["n_graphml"] = len(list(out_dir.glob("*.graphml")))
    return res


@app.function(
    image=acc_image,
    cpu=16,
    memory=65536,
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_acc_trace_gemma_batch(
    task: str,
    n_prompts: int,
    batch_idx: int,
    seed: int = 0,
    run_namespace: str = "main",
    force: bool = False,
) -> dict[str, Any]:
    vol.reload()
    if batch_idx == 0:
        _capture_env_manifest("/opt/acc", f"acc_gemma-2-2b_{task}")
    base = _ensure_acc_links(run_namespace)
    out_dir = base / "traced_graphs" / "gemma-2-2b" / task
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size = 8 if task == "ioi" else 20
    expected_range = range(batch_size * batch_idx, min(batch_size * (batch_idx + 1), n_prompts))
    marker = base / "tracing_results" / f"gemma-2-2b_{task}_{n_prompts}_{seed}_{batch_idx}.hdf5"
    if marker.exists() and not force:
        return {
            "status": "skipped_existing",
            "method": "acc",
            "model": "gemma-2-2b",
            "task": task,
            "batch_idx": batch_idx,
            "n_prompts_range": [expected_range.start, expected_range.stop - 1],
        }

    cmd = [
        "python",
        "tracing.py",
        "-m", "gemma-2-2b",
        "-t", task,
        "-n", str(n_prompts),
        "-s", str(seed),
        "-d", "cpu",
        "-le",
        "-b", str(batch_idx),
    ]
    res = _run_logged_cmd(
        cmd, "/opt/acc", f"acc_trace_{run_namespace}_gemma-2-2b_{task}_b{batch_idx:02d}"
    )
    res["method"] = "acc"
    res["model"] = "gemma-2-2b"
    res["task"] = task
    res["batch_idx"] = batch_idx
    return res


@app.function(
    image=acc_image,
    cpu=16,
    memory=32768,
    timeout=7200,
    volumes={"/vol": vol},
)
def run_acc_interventions_and_compare(
    model_cli: str,
    model_short: str,
    task: str,
    n_prompts: int,
    seed: int = 0,
    run_namespace: str = "main",
    thresholds: list[float] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    vol.reload()
    _capture_env_manifest("/opt/acc", f"acc_interv_{model_short}_{task}")
    base = _ensure_acc_links(run_namespace)
    thresholds = thresholds or [0.2, 0.1]

    steps: list[dict[str, Any]] = []

    # Step 1: graphs_unification.py
    res = _run_logged_cmd(
        ["python", "graphs_unification.py", "-m", model_short, "-t", task],
        "/opt/acc",
        f"acc_unify_{run_namespace}_{model_short}_{task}",
    )
    steps.append({"step": "unify", **res})
    if res["returncode"] != 0:
        return {"method": "acc", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    # Step 2: interventions.py -ig (writes interventions_graph_{model_short}_{task}_n{N}_{seed}_combined_0.01.graphml in cwd)
    vol_ig = base / f"interventions_graph_{model_short}_{task}_n{n_prompts}_{seed}_combined_0.01.graphml"
    cwd_ig = Path("/opt/acc") / vol_ig.name
    if vol_ig.exists() and not force:
        shutil.copy2(vol_ig, cwd_ig)
        steps.append({"step": "interventions_ig", "status": "skipped_existing", "returncode": 0})
    else:
        res = _run_logged_cmd(
            ["python", "interventions.py", "-m", model_cli, "-t", task, "-n", str(n_prompts), "-s", str(seed), "-ig"],
            "/opt/acc",
            f"acc_interv_ig_{run_namespace}_{model_short}_{task}",
        )
        steps.append({"step": "interventions_ig", **res})
        if res["returncode"] != 0:
            return {"method": "acc", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}
        if cwd_ig.exists():
            shutil.copy2(cwd_ig, vol_ig)
            vol.commit()

    # Step 3: interventions_graph_pruning.py (uses short model name)
    res = _run_logged_cmd(
        ["python", "interventions_graph_pruning.py", "-m", model_short, "-t", task, "-n", str(n_prompts)],
        "/opt/acc",
        f"acc_prune_{run_namespace}_{model_short}_{task}",
    )
    steps.append({"step": "prune", **res})
    if res["returncode"] != 0:
        return {"method": "acc", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    # Step 4: circuit_comparison.py (uses short model name)
    for th in thresholds:
        res = _run_logged_cmd(
            ["python", "circuit_comparison.py", "-m", model_short, "-t", task, "-th", str(th), "-i"],
            "/opt/acc",
            f"acc_cmp_{run_namespace}_{model_short}_{task}_th{th}",
        )
        steps.append({"step": f"compare_th{th}", **res})
        if res["returncode"] != 0:
            return {"method": "acc", "model": model_short, "task": task, "returncode": res["returncode"], "steps": steps}

    return {"method": "acc", "model": model_short, "task": task, "returncode": 0, "steps": steps}


# ---------------------------------------------------------------------------
# Remote summary & artifact extraction from Modal Volume
# ---------------------------------------------------------------------------


@app.function(
    image=accpp_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
)
def collect_volume_summary(run_namespace: str = "main") -> dict[str, Any]:
    import ast
    import networkx as nx
    import numpy as np
    import pandas as pd

    vol.reload()

    def _stats_for_dir(gdir: Path) -> dict[str, Any] | None:
        files = sorted(gdir.glob("*.graphml"))
        if not files:
            return None
        n_nodes, n_edges, in_degs = [], [], []
        for fp in files:
            G = nx.read_graphml(fp, force_multigraph=True)
            n_nodes.append(G.number_of_nodes())
            n_edges.append(G.number_of_edges())
            in_degs.extend(int(d) for _, d in G.in_degree() if d > 0)
        n = len(files)
        ddof = 1 if n > 1 else 0
        nsd = float(np.std(n_nodes, ddof=ddof))
        esd = float(np.std(n_edges, ddof=ddof))
        return {
            "n_traced": n,
            "nodes_mean": float(np.mean(n_nodes)),
            "nodes_sd": nsd,
            "nodes_se": float(nsd / math.sqrt(n)),
            "nodes_median": float(np.median(n_nodes)),
            "edges_mean": float(np.mean(n_edges)),
            "edges_sd": esd,
            "edges_se": float(esd / math.sqrt(n)),
            "edges_median": float(np.median(n_edges)),
            "in_degree_quantiles": {
                str(q): float(np.quantile(in_degs, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
            } if in_degs else {},
        }

    settings = [
        ("gemma-2-2b", "ioi"),
        ("gpt2-small", "ioi"),
        ("pythia-160m", "ioi"),
        ("gemma-2-2b", "gp"),
        ("gpt2-small", "gp"),
        ("pythia-160m", "gp"),
        ("gpt2-small", "gt"),
        ("pythia-160m", "gt"),
    ]

    graph_stats: dict[str, dict[str, Any]] = {"acc": {}, "accpp": {}}
    for model_short, task in settings:
        sid = f"{model_short}__{task}"
        acc_dir = Path(f"/vol/acc/{run_namespace}/traced_graphs/{model_short}/{task}")
        accpp_dir = Path(f"/vol/accpp/{run_namespace}/data/traced_graphs/{model_short}/{task}")
        if (s := _stats_for_dir(acc_dir)) is not None:
            graph_stats["acc"][sid] = s
        if (s := _stats_for_dir(accpp_dir)) is not None:
            graph_stats["accpp"][sid] = s

    # Parse circuit comparison CSVs + full threshold sweep from combined_graphs_intervention
    def _parse_cmp_csv(csv_path: Path) -> dict[str, float] | None:
        if not csv_path.exists():
            return None
        df = pd.read_csv(csv_path)
        ours = df[df["Method B"].str.startswith("Ours")]
        if ours.empty:
            return None
        out = {}
        for _, row in ours.iterrows():
            m = row["Metric"].lower().replace("-score", "")
            out[m] = float(row["Value"])
        return out

    fig23_settings = [
        ("gpt2-small", "ioi"),
        ("pythia-160m", "ioi"),
        ("gpt2-small", "gp"),
        ("gpt2-small", "gt"),
    ]
    fig23: dict[str, dict[str, Any]] = {"acc": {}, "accpp": {}}

    for model_short, task in fig23_settings:
        sid = f"{model_short}__{task}"
        # ACC++ primary threshold 0.1 (from run_interventions_pipeline.sh), also record 0.2
        accpp_cmp_dir = Path(f"/vol/accpp/{run_namespace}/data/circuit_comparison")
        all_pp = {}
        for th in ("0.1", "0.2"):
            parsed = _parse_cmp_csv(accpp_cmp_dir / f"{model_short}_{task}_{th}.csv")
            if parsed:
                all_pp[th] = parsed
        if all_pp:
            primary_th = "0.1" if "0.1" in all_pp else next(iter(all_pp))
            fig23["accpp"][sid] = {
                "threshold": float(primary_th),
                **all_pp[primary_th],
                "all_thresholds": all_pp,
            }

        # ACC primary threshold 0.2 (from circuit_comparison.sh), also record 0.1
        acc_cmp_dir = Path(f"/vol/acc/{run_namespace}/circuit_comparison")
        all_acc = {}
        for th in ("0.2", "0.1"):
            parsed = _parse_cmp_csv(acc_cmp_dir / f"{model_short}_{task}_{th}.csv")
            if parsed:
                all_acc[th] = parsed
        if all_acc:
            primary_th = "0.2" if "0.2" in all_acc else next(iter(all_acc))
            fig23["acc"][sid] = {
                "threshold": float(primary_th),
                **all_acc[primary_th],
                "all_thresholds": all_acc,
            }

    manifests = {}
    mdir = Path("/vol/manifests")
    if mdir.exists():
        for mf in sorted(mdir.glob("*.json")):
            with open(mf, encoding="utf-8") as f:
                manifests[mf.stem] = json.load(f)

    log_files = sorted(p.name for p in Path("/vol/logs").glob("*.log")) if Path("/vol/logs").exists() else []

    return {
        "run_namespace": run_namespace,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "graph_stats": graph_stats,
        "fig23": fig23,
        "manifests": manifests,
        "remote_log_files": log_files,
    }


@app.function(
    image=accpp_image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/vol": vol},
)
def fetch_remote_logs(log_names: list[str] | None = None) -> dict[str, str]:
    vol.reload()
    log_dir = Path("/vol/logs")
    if not log_dir.exists():
        return {}
    selected = sorted(log_dir.glob("*.log"))
    if log_names is not None:
        wanted = set(log_names)
        selected = [p for p in selected if p.name in wanted]
    return {p.name: p.read_text(encoding="utf-8", errors="replace") for p in selected}


# ---------------------------------------------------------------------------
# Local CLI entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    profile: str = "smoke",
    force: bool = False,
    fetch_logs: bool = True,
) -> None:
    repro_root = Path(__file__).resolve().parent.parent
    with open(repro_root / "configs" / "experiments.json", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    settings_by_id = {s["id"]: s for s in cfg["table1_settings"]}

    if profile == "summary":
        summary = collect_volume_summary.remote(run_namespace="main")
        out_path = repro_root / "results" / "modal_raw_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
        if fetch_logs:
            logs_map = fetch_remote_logs.remote()
            remote_logs_dir = repro_root / "logs" / "remote"
            remote_logs_dir.mkdir(parents=True, exist_ok=True)
            for name, content in logs_map.items():
                (remote_logs_dir / name).write_text(content, encoding="utf-8")
            print(f"Synced {len(logs_map)} remote log(s) to {remote_logs_dir}")
        return

    if profile not in cfg["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'. Valid: {list(cfg['profiles'].keys()) + ['summary']}")

    prof = cfg["profiles"][profile]
    run_namespace = "smoke" if profile == "smoke" else "main"
    override_n = prof["override_n_prompts"]
    run_interventions = bool(prof["run_interventions"])
    selected_settings = [settings_by_id[sid] for sid in prof["settings"]]

    print(f"=== Modal profile='{profile}' (namespace='{run_namespace}', settings={len(selected_settings)}) ===")

    results_log: list[dict[str, Any]] = []

    # 1. Precompute ACC Omega caches if Pythia or Gemma are included
    models_needed = {s["model_short"] for s in selected_settings}
    if "pythia-160m" in models_needed:
        print(">>> Precomputing original ACC Pythia-160M Omega SVD cache...")
        r = compute_acc_pythia_omega.remote(force=force)
        print("  Pythia Omega result:", {k: v for k, v in r.items() if k != "tail"})
        results_log.append({"stage": "acc_omega_pythia", **r})
        if r.get("returncode", 0) != 0:
            raise RuntimeError(f"Pythia Omega SVD failed:\n{r.get('tail', '')}")

    if "gemma-2-2b" in models_needed:
        print(">>> Precomputing original ACC Gemma-2 2B Omega SVD cache (26 layers in parallel)...")
        layer_results = list(compute_acc_gemma_omega_layer.map(range(26), [force] * 26))
        failed = [r for r in layer_results if r.get("returncode", 0) != 0]
        print(f"  Gemma Omega layers complete: {26 - len(failed)}/26 succeeded")
        results_log.append({"stage": "acc_omega_gemma", "n_layers": 26, "n_failed": len(failed)})
        if failed:
            raise RuntimeError(f"Gemma Omega SVD failed on layers {[r['layer'] for r in failed]}")

    # 2. Trace ACC++ and ACC for each setting
    for s in selected_settings:
        model_cli = s["model_cli"]
        model_short = s["model_short"]
        task = s["task"]
        n_prompts = override_n if override_n is not None else s["n_prompts"]

        print(f"\n>>> Setting {s['id']} (n={n_prompts}, seed={seed})")
        if model_short == "gemma-2-2b":
            # Launch ACC++ GPU tracing and parallel ACC CPU batched tracing
            print(f"  Running ACC++ tracing on A100-80GB ({model_short}/{task})...")
            r_pp = run_accpp_trace_gemma.remote(
                task=task, n_prompts=n_prompts, seed=seed, run_namespace=run_namespace, batch_size=16, force=force
            )
            print("  ACC++ result:", {k: v for k, v in r_pp.items() if k != "tail"})
            results_log.append({"stage": f"accpp_trace_{s['id']}", **r_pp})

            batch_size = 8 if task == "ioi" else 20
            n_batches = n_prompts // batch_size
            print(f"  Running ACC batched tracing ({n_batches} batches in parallel, {model_short}/{task})...")
            acc_batch_res = list(
                run_acc_trace_gemma_batch.map(
                    [task] * n_batches,
                    [n_prompts] * n_batches,
                    list(range(n_batches)),
                    [seed] * n_batches,
                    [run_namespace] * n_batches,
                    [force] * n_batches,
                )
            )
            n_fail = sum(1 for r in acc_batch_res if r.get("returncode", 0) != 0)
            print(f"  ACC batches complete: {n_batches - n_fail}/{n_batches} succeeded")
            results_log.append({"stage": f"acc_trace_{s['id']}", "n_batches": n_batches, "n_failed": n_fail})
        else:
            # Run ACC++ (L4 GPU) and ACC (16-core CPU) concurrently via .spawn()
            h_pp = run_accpp_trace_small.spawn(
                model_cli=model_cli,
                model_short=model_short,
                task=task,
                n_prompts=n_prompts,
                seed=seed,
                run_namespace=run_namespace,
                force=force,
            )
            h_acc = run_acc_trace_small.spawn(
                model_cli=model_cli,
                model_short=model_short,
                task=task,
                n_prompts=n_prompts,
                seed=seed,
                run_namespace=run_namespace,
                force=force,
            )
            r_pp = h_pp.get()
            r_acc = h_acc.get()
            print("  ACC++ result:", {k: v for k, v in r_pp.items() if k != "tail"})
            print("  ACC   result:", {k: v for k, v in r_acc.items() if k != "tail"})
            results_log.append({"stage": f"accpp_trace_{s['id']}", **r_pp})
            results_log.append({"stage": f"acc_trace_{s['id']}", **r_acc})

    # 3. Reference-circuit interventions & Figure 23 comparison (where applicable)
    if run_interventions:
        fig23_targets = [s for s in selected_settings if s.get("has_fig23")]
        for s in fig23_targets:
            model_cli = s["model_cli"]
            model_short = s["model_short"]
            task = s["task"]
            n_prompts = s["n_prompts"]
            print(f"\n>>> Figure 23 interventions & circuit comparison: {s['id']}")
            h_pp = run_accpp_interventions_and_compare.spawn(
                model_cli=model_cli,
                model_short=model_short,
                task=task,
                n_prompts=n_prompts,
                seed=seed,
                run_namespace=run_namespace,
                force=force,
            )
            h_acc = run_acc_interventions_and_compare.spawn(
                model_cli=model_cli,
                model_short=model_short,
                task=task,
                n_prompts=n_prompts,
                seed=seed,
                run_namespace=run_namespace,
                force=force,
            )
            r_pp = h_pp.get()
            r_acc = h_acc.get()
            print("  ACC++ Fig23 rc:", r_pp.get("returncode"))
            print("  ACC   Fig23 rc:", r_acc.get("returncode"))
            results_log.append({"stage": f"accpp_fig23_{s['id']}", "returncode": r_pp.get("returncode")})
            results_log.append({"stage": f"acc_fig23_{s['id']}", "returncode": r_acc.get("returncode")})

    # 4. Collect remote summary & logs back to local repro folder
    print(f"\n>>> Collecting summary from Modal Volume (namespace='{run_namespace}')...")
    summary = collect_volume_summary.remote(run_namespace=run_namespace)
    summary["dispatch_results"] = [
        {k: v for k, v in r.items() if k != "tail"} for r in results_log
    ]
    out_name = "modal_smoke_summary.json" if profile == "smoke" else "modal_raw_summary.json"
    out_path = repro_root / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")

    if summary.get("manifests"):
        hw_path = repro_root / "env" / "hardware_manifest.json"
        hw_path.write_text(json.dumps(summary["manifests"], indent=2), encoding="utf-8")
        print(f"Wrote {hw_path}")

    if fetch_logs:
        logs_map = fetch_remote_logs.remote()
        remote_logs_dir = repro_root / "logs" / "remote"
        remote_logs_dir.mkdir(parents=True, exist_ok=True)
        for name, content in logs_map.items():
            (remote_logs_dir / name).write_text(content, encoding="utf-8")
        print(f"Synced {len(logs_map)} remote log(s) to {remote_logs_dir}")
