"""Single reproducible entrypoint for Diversity Curves (arXiv:2605.06466) Docker reproduction.

Runs inside the pinned Docker container (`diversity-curves-repro:2605.06466`) when invoked from
the host, or executes directly when `--in-container` is supplied. Every run's complete stdout/stderr
is saved immutably to `logs/` and indexed in `logs/runs_manifest.jsonl`, including failed runs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = "diversity-curves-repro:2605.06466"

PROFILE_COMMANDS: dict[str, list[list[str]]] = {
    "test": [["pytest", "-v", "tests/"]],
    "smoke": [["python", "scripts/run_table1.py", "--profile", "smoke"]],
    "primary": [["python", "scripts/run_table1.py", "--profile", "primary"]],
    "sensitivity": [["python", "scripts/run_diagnostics.py"]],
    "summarize": [["python", "scripts/summarize_results.py"]],
}
FULL_SEQUENCE = ["test", "smoke", "primary", "sensitivity", "summarize"]


def _append_manifest(record: dict) -> None:
    manifest_path = WORKSPACE / "logs" / "runs_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def run_step(step_name: str, container_cmd: list[str], image: str, in_container: bool) -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = WORKSPACE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{ts}_{step_name}.log"
    # Guarantee uniqueness even if two steps start within the same second
    suffix = 1
    while log_file.exists():
        log_file = log_dir / f"{ts}_{step_name}_{suffix}.log"
        suffix += 1

    if in_container:
        exec_cmd = container_cmd
        logged_cmd = " ".join(container_cmd)
        cwd = str(WORKSPACE)
    else:
        exec_cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{WORKSPACE}:/workspace",
            "-w",
            "/workspace",
            image,
            *container_cmd,
        ]
        # Avoid embedding local host home paths in logged metadata
        logged_cmd = f"docker run --rm -v <REPRO_DIR>:/workspace -w /workspace {image} " + " ".join(container_cmd)
        cwd = str(WORKSPACE)

    print(f"\n=== [{step_name}] {logged_cmd} ===")
    t0 = time.perf_counter()
    with log_file.open("w", encoding="utf-8", errors="replace") as lf:
        lf.write(f"# step: {step_name}\n")
        lf.write(f"# started_utc: {datetime.now(timezone.utc).isoformat()}\n")
        lf.write(f"# command: {logged_cmd}\n\n")
        lf.flush()

        proc = subprocess.Popen(
            exec_cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        proc.wait()
        elapsed = time.perf_counter() - t0
        lf.write(f"\n# exit_code: {proc.returncode}\n")
        lf.write(f"# elapsed_seconds: {elapsed:.3f}\n")

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": step_name,
        "execution_mode": "in_container" if in_container else "docker_host",
        "docker_image": image,
        "command": logged_cmd,
        "exit_code": proc.returncode,
        "elapsed_seconds": round(elapsed, 3),
        "log_file": str(log_file.relative_to(WORKSPACE)).replace("\\", "/"),
    }
    _append_manifest(record)
    print(f"=== [{step_name}] exit={proc.returncode} elapsed={elapsed:.2f}s log={record['log_file']} ===")
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Diversity Curves (arXiv:2605.06466) reproduction")
    parser.add_argument(
        "--profile",
        choices=["test", "smoke", "primary", "sensitivity", "summarize", "full"],
        default="full",
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--in-container", action="store_true", help="Run commands directly without docker wrapper")
    args = parser.parse_args()

    steps = FULL_SEQUENCE if args.profile == "full" else [args.profile]
    for step in steps:
        for cmd in PROFILE_COMMANDS[step]:
            rc = run_step(step, cmd, image=args.image, in_container=args.in_container)
            if rc != 0:
                print(f"Step '{step}' failed with exit code {rc}. Stopping.", file=sys.stderr)
                sys.exit(rc)


if __name__ == "__main__":
    main()
