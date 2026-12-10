"""Host entry point for the arXiv:2603.05228 reproduction (standard library only).

Runs each step inside the pinned Docker image and keeps an immutable log per step:

    docker build -f env/Dockerfile -t grokking-repro:2603.05228 .
    python scripts/run_all.py --profile full              # every step, in order
    python scripts/run_all.py --profile core              # pre-registered core steps only
    python scripts/run_all.py --steps faithful,timing     # explicit steps
    python scripts/run_all.py --steps cpu_path --workers 2

Steps: test, smoke, faithful, timing, heads, matched, repeat, extended, ext100k, cpu_path, analyze, package.
GPU steps add `--gpus all`. Inside a container (or any Linux machine with env/requirements.txt installed), add
--in-container to run the steps directly. Interrupted training steps resume: finished runs are skipped.

Unattended runs that must not depend on a terminal or IDE session: run the whole queue in one detached container.

    docker run -d --init --gpus all --name gg-queue-gpu -e GG_IMAGE_ID=<image id> -v "$PWD:/workspace" -w /workspace \
        grokking-repro:2603.05228 python -u scripts/run_all.py --in-container --steps faithful,timing --keep-going
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
IMAGE = "grokking-repro:2603.05228"
LOGS = WORKSPACE / "logs"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (reverts automatically when it exits)."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:  # noqa: BLE001
            pass


def image_id(image: str) -> str | None:
    try:
        out = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True, timeout=60)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def step_command(step: str, device: str, args: argparse.Namespace) -> tuple[list[str], str]:
    inner = ["python", "-u", "scripts/run_profile.py", "--profile", step]
    if args.workers:
        inner += ["--workers", str(args.workers)]
    if args.in_container:
        return [sys.executable] + inner[1:], " ".join(inner)
    name = f"gg-{step.replace('_', '-')}-{utc_stamp().lower()}"
    cmd = ["docker", "run", "--rm", "--init", "--name", name, "-e", f"GG_IMAGE={args.image}",
           "-e", f"GG_IMAGE_ID={image_id(args.image) or ''}"]
    if device == "cuda":
        cmd += ["--gpus", "all"]
    cmd += ["-v", f"{WORKSPACE}:/workspace", "-w", "/workspace", args.image] + inner
    shown = " ".join(cmd).replace(str(WORKSPACE), "<REPRO_DIR>")
    return cmd, shown


def run_step(step: str, device: str, args: argparse.Namespace) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log_file = LOGS / f"{utc_stamp()}_{step}.log"
    n = 1
    while log_file.exists():
        log_file = LOGS / f"{utc_stamp()}_{step}_{n}.log"
        n += 1
    cmd, shown = step_command(step, device, args)
    img = os.environ.get("GG_IMAGE_ID") if args.in_container else image_id(args.image)
    print(f"\n=== [{step}] {shown} ===", flush=True)
    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8", errors="replace", newline="\n") as lf:
        lf.write(f"# step: {step}\n# started_utc: {utc_now()}\n# command: {shown}\n# image: {args.image} {img or ''}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        proc.wait()
        elapsed = time.perf_counter() - t0
        lf.write(f"\n# exit_code: {proc.returncode}\n# elapsed_seconds: {elapsed:.1f}\n")
    record = {"timestamp_utc": utc_now(), "step": step, "device": device, "execution_mode": "in_container" if args.in_container else "docker_host",
              "image": args.image, "image_id": img, "command": shown, "exit_code": proc.returncode,
              "elapsed_seconds": round(elapsed, 1), "log_file": log_file.relative_to(WORKSPACE).as_posix()}
    with open(LOGS / "runs_manifest.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"=== [{step}] exit={proc.returncode} elapsed={elapsed:.0f}s log={record['log_file']} ===", flush=True)
    return proc.returncode


def main() -> None:
    cfg = json.loads((WORKSPACE / "configs" / "experiments.json").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(cfg["sequences"]) + sorted(cfg["profiles"]), default=None)
    ap.add_argument("--steps", default=None, help="comma-separated steps (alternative to --profile)")
    ap.add_argument("--workers", type=int, default=None, help="parallel runs per step (default: smoke calibration / config)")
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--in-container", action="store_true", help="run steps directly instead of through docker")
    ap.add_argument("--keep-going", action="store_true", help="continue with later steps after a failed step")
    args = ap.parse_args()
    if args.steps:
        steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    elif args.profile in cfg["sequences"]:
        steps = cfg["sequences"][args.profile]
    elif args.profile:
        steps = [args.profile]
    else:
        ap.error("give --profile or --steps")
    unknown = [s for s in steps if s not in cfg["profiles"]]
    if unknown:
        ap.error(f"unknown steps: {unknown}")
    keep_awake()
    for step in steps:
        rc = run_step(step, cfg["profiles"][step].get("device", "cpu"), args)
        if rc != 0 and not args.keep_going:
            print(f"Step '{step}' failed with exit code {rc}. Stopping.", file=sys.stderr)
            sys.exit(rc)


if __name__ == "__main__":
    main()
