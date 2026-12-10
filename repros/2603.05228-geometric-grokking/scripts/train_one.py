"""Run exactly one training run described by a JSON spec and write its record atomically.

Called by run_profile.py (one subprocess per run). A failed run writes its record (with the traceback) to
results/raw/<profile>/failed/ and exits non-zero; complete records are never overwritten by failures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA is initialised

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (WORKSPACE, atomic_write_json, determinism_state, env_info, log, set_determinism,  # noqa: E402
                    spec_sha256, training_code_hashes, utc_now, utc_stamp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec-json", required=True, help="run spec as a JSON string")
    args = ap.parse_args()
    spec = json.loads(args.spec_json)

    record = {
        "schema": "gg-run/v1",
        "status": "running",
        "run_id": spec["run_id"],
        "profile": spec["profile"],
        "spec": spec,
        "spec_sha256": spec_sha256(spec),
        "started_utc": utc_now(),
        "code_sha256": training_code_hashes(),
    }
    out_path = WORKSPACE / spec["out"]
    try:
        import torch

        if spec.get("threads"):
            torch.set_num_threads(int(spec["threads"]))
        record["determinism_requested"] = spec["determinism"]
        set_determinism(spec["determinism"])
        if spec["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("spec requests CUDA but no GPU is visible (run the container with --gpus all)")
        if spec["impl"] == "upstream":
            from upstream_harness import run_upstream

            result = run_upstream(spec, log=log)
        else:
            from grokking import run_ours

            result = run_ours(spec, log=log)
        record.update(result)
        record["determinism"] = determinism_state()
        record["env"] = env_info(spec["device"])
        if spec["device"] == "cuda":
            record["env"]["max_memory_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        record["status"] = "complete"
        record["ended_utc"] = utc_now()
        atomic_write_json(out_path, record)
        log(f"complete: {spec['run_id']} -> {spec['out']} ({record['runtime_s']:.1f} s)")
        return 0
    except Exception:  # noqa: BLE001 - every failure is recorded, then the process exits non-zero
        record["status"] = "failed"
        record["ended_utc"] = utc_now()
        record["error"] = traceback.format_exc()
        failed = out_path.parent / "failed" / f"{spec['run_id']}__{utc_stamp()}.json"
        atomic_write_json(failed, record)
        print(record["error"], file=sys.stderr, flush=True)
        log(f"FAILED: {spec['run_id']} (record: {failed.relative_to(WORKSPACE).as_posix()})")
        return 1


if __name__ == "__main__":
    sys.exit(main())
