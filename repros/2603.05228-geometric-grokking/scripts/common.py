"""Shared helpers for the arXiv:2603.05228 reproduction: paths, config, determinism, environment capture, atomic I/O."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent.parent
CONFIG_PATH = WORKSPACE / "configs" / "experiments.json"
RESULTS_DIR = WORKSPACE / "results"
RAW_DIR = RESULTS_DIR / "raw"
LOGS_DIR = WORKSPACE / "logs"
ARTIFACTS_DIR = WORKSPACE / "artifacts"

UPSTREAM_COMMIT = "a73f13ec9c5b5af6b8abee796956b0a52927e76a"
UPSTREAM_NOTEBOOK_SHA256 = "c02ff7995e7532012a1b144041cad96c904ce582588406ad1c99f5cd0bcc6605"
UPSTREAM_NOTEBOOK = Path(os.environ.get("UPSTREAM_NOTEBOOK", "/opt/upstream/Final_No_attention_all_models.ipynb"))

# Files whose content determines training results; their hashes are stored in every run record.
TRAINING_CODE_FILES = ("common.py", "grokking.py", "upstream_harness.py", "train_one.py")

DETERMINISM_MODES = ("full", "full_warn_only", "upstream_flags_only")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    """Workspace-relative POSIX path (never an absolute host path)."""
    try:
        return Path(path).resolve().relative_to(WORKSPACE).as_posix()
    except ValueError:
        return Path(path).as_posix()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def spec_sha256(spec: dict[str, Any]) -> str:
    """Hash of the fields that define an experiment (paths and bookkeeping excluded)."""
    ignore = {"out", "weights_out", "profile", "sub", "label", "run_id"}
    return sha256_bytes(canonical_json({k: v for k, v in spec.items() if k not in ignore}).encode())


def training_code_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {name: sha256_file(here / name) for name in TRAINING_CODE_FILES if (here / name).exists()}


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any, indent: int | None = 1) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, allow_nan=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_determinism(mode: str) -> dict[str, Any]:
    """Configure PyTorch determinism. Must be called before the first CUDA operation."""
    import torch

    if mode not in DETERMINISM_MODES:
        raise ValueError(f"unknown determinism mode {mode!r}")
    if mode in ("full", "full_warn_only"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=(mode == "full_warn_only"))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Only what the authors' notebook itself sets (its set_seed() turns on cudnn.deterministic).
        torch.use_deterministic_algorithms(False)
    # TF32 is already off for float32 matmuls by default; enforce and record it.
    torch.set_float32_matmul_precision("highest")
    return determinism_state()


def determinism_state() -> dict[str, Any]:
    import torch

    state: dict[str, Any] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    matmul = torch.backends.cuda.matmul
    for attr in ("fp32_precision", "allow_tf32"):
        try:
            state[f"cuda_matmul_{attr}"] = getattr(matmul, attr)
            break
        except Exception:  # noqa: BLE001 - attribute availability differs across torch versions
            continue
    return state


def env_info(device: str | None = None) -> dict[str, Any]:
    import numpy as np
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "num_threads": torch.get_num_threads(),
        "device": device,
    }
    try:
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        info["cudnn"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_capability=f"{props.major}.{props.minor}",
            gpu_total_mib=round(props.total_memory / 2**20),
            gpu_multiprocessors=props.multi_processor_count,
        )
    return info


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def python_executable() -> str:
    return sys.executable
