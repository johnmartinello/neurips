"""Single start-to-finish entrypoint for ACC++ (arXiv:2602.13483) reproduction.

Runs the selected Modal profile, preserves immutable local + remote logs,
updates `logs/runs_manifest.jsonl`, aggregates Table 1 & Figure 23 outputs,
and runs the pre-publish PII/secret scanner.

Examples:
    python scripts/run_all.py --profile smoke
    python scripts/run_all.py --profile partial
    python scripts/run_all.py --profile non_gemma
    python scripts/run_all.py --profile gemma
    python scripts/run_all.py --profile full
    python scripts/run_all.py --profile summary
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent


def _append_manifest(entry: dict) -> None:
    manifest_path = REPRO_ROOT / "logs" / "runs_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ACC++ reproduction pipeline on Modal")
    parser.add_argument(
        "--profile",
        choices=["smoke", "partial", "non_gemma", "gemma", "full", "summary"],
        default="partial",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs exist on Modal Volume")
    parser.add_argument("--skip_summarize", action="store_true")
    parser.add_argument("--skip_pii_scan", action="store_true")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = REPRO_ROOT / "logs" / f"run_{args.profile}_{ts}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "scripts/run_modal.py",
        "--profile",
        args.profile,
    ]
    if args.force:
        cmd.append("--force")

    display_cmd = "python -m modal run scripts/run_modal.py --profile " + args.profile + (
        " --force" if args.force else ""
    )
    print(f"Launching: {display_cmd}")
    print(f"Logging stdout/stderr to: {log_path.relative_to(REPRO_ROOT)}")

    t0 = time.time()
    lines: list[str] = []
    home_str = str(Path.home())
    home_fwd = home_str.replace("\\", "/")
    with subprocess.Popen(
        cmd,
        cwd=str(REPRO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            clean_line = line.replace(home_str, "<HOME>").replace(home_fwd, "<HOME>")
            lines.append(clean_line)
        rc = proc.wait()
    elapsed = round(time.time() - t0, 2)

    header = (
        f"# PROFILE: {args.profile}\n"
        f"# CMD: {display_cmd}\n"
        f"# START_UTC: {ts}\n"
        f"# EXIT_CODE: {rc}\n"
        f"# ELAPSED_SEC: {elapsed}\n"
        f"{'=' * 72}\n"
    )
    log_path.write_text(header + "".join(lines), encoding="utf-8")

    _append_manifest({
        "timestamp_utc": ts,
        "profile": args.profile,
        "force": args.force,
        "returncode": rc,
        "elapsed_sec": elapsed,
        "log_file": str(log_path.relative_to(REPRO_ROOT)),
    })

    if rc != 0:
        print(f"Modal run exited with code {rc}. Full log preserved at {log_path}.")
        sys.exit(rc)

    raw_summary = REPRO_ROOT / "results" / (
        "modal_smoke_summary.json" if args.profile == "smoke" else "modal_raw_summary.json"
    )
    if not args.skip_summarize and args.profile != "smoke" and raw_summary.exists():
        print("\n>>> Running summarize_results.py...")
        subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "summarize_results.py"), "--raw", str(raw_summary)],
            cwd=str(REPRO_ROOT),
            check=True,
        )

    if not args.skip_pii_scan:
        print("\n>>> Running pre-publish PII/secret scanner...")
        scan_rc = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "scrub_pii.py"), str(REPRO_ROOT)],
            cwd=str(REPRO_ROOT),
        ).returncode
        if scan_rc != 0:
            print("WARNING: PII/secret scanner reported findings (see output above).")


if __name__ == "__main__":
    main()
