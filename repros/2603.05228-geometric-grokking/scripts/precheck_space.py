"""Local mirror of the submission form's automated checks, run on the files that would be uploaded to the Space.

    python scripts/precheck_space.py                    # check only
    python scripts/precheck_space.py --stage dist/space # check, then copy exactly the checked files for `hf upload`

The upload set is this directory minus EXCLUDE (build entries, weights and traces are published separately).
Required checks mirror https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form (checks.py).
Exit code 1 if a required check fails (nothing is staged then).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scrub_pii import scan_text  # noqa: E402

WORKSPACE = Path(__file__).resolve().parent.parent
EXCLUDE = ("explainer/", "open_artifact/", "artifacts/", "traces/", "dist/", "PUBLISHING.md", ".venv/", "__pycache__/", ".pytest_cache/", "upstream/")
CODE_EXT = {".py", ".sh", ".ipynb", ".jl", ".r", ".cpp", ".cu", ".rs", ".js", ".ts"}
ENV_FILES = {"requirements.txt", "uv.lock", "pyproject.toml", "dockerfile", "environment.yml", "environment.yaml"}
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".log", ".csv", ".tsv", ".ipynb", ".html", ".js", ".css", ""}
REPORTED = ("reported", "paper", "claimed", "expected", "target")
MEASURED = ("measured", "reproduc", "ours", "observed", "replicat", "independent")


def upload_set() -> list[str]:
    files = []
    for p in WORKSPACE.rglob("*"):
        if p.is_file():
            rp = p.relative_to(WORKSPACE).as_posix()
            if not any(rp.startswith(x) or f"/{x}" in f"/{rp}" for x in EXCLUDE):
                files.append(rp)
    return sorted(files)


def keys(o, depth=3) -> set[str]:
    if depth < 0:
        return set()
    if isinstance(o, dict):
        out = {str(k).lower() for k in o}
        for v in o.values():
            out |= keys(v, depth - 1)
        return out
    if isinstance(o, list):
        return set().union(*[keys(v, depth - 1) for v in o[:50]]) if o else set()
    return set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=None, help="new or empty folder to copy the upload set into when all checks pass")
    args = ap.parse_args()
    files = upload_set()
    readme = (WORKSPACE / "README.md").read_text(encoding="utf-8") if "README.md" in files else ""
    items: list[tuple[str, str, str, bool]] = []

    def add(name, ok, detail, required=True):
        items.append((name, "PASS" if ok else ("FAIL" if required else "WARN"), detail, required))

    add("README.md present", bool(readme), "README.md")
    add("README names the paper (2603.05228)", "2603.05228" in readme, "arXiv ID in README")
    code = [f for f in files if Path(f).suffix.lower() in CODE_EXT and Path(f).name != "app.py"]
    add("Code", bool(code), f"{len(code)} code files")
    env = [f for f in files if Path(f).name.lower() in ENV_FILES]
    add("Environment file", bool(env), ", ".join(env))
    req = WORKSPACE / "env" / "requirements.txt"
    if req.exists():
        lines = [l.strip() for l in req.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        unpinned = [l for l in lines if "==" not in l]
        add("Environment pinned (==)", not unpinned, f"{len(lines)} packages, {len(unpinned)} unpinned")
    add("Exact environment (Dockerfile or lockfile)", any(Path(f).name.lower() in ("dockerfile", "uv.lock") for f in files), "env/Dockerfile", required=False)
    table = re.search(r"^\s*\|.*\|\s*$\n^\s*\|\s*:?-{3,}", readme, re.M)
    add("Results table in README", bool(table), "markdown table with paper vs ours")
    logs = [f for f in files if Path(f).suffix in (".log", ".out", ".err") or re.search(r"(^|/)logs?/", f)]
    add("Logs", bool(logs), f"{len(logs)} log files")
    verdicts = {w for w in ("verified", "falsified", "inconclusive") if re.search(rf"\b{w}\b", readme, re.I)}
    add("Verdict stated in README", bool(verdicts), ", ".join(sorted(verdicts)))
    rj = WORKSPACE / "results.json"
    if rj.exists():
        k = keys(json.loads(rj.read_text(encoding="utf-8")))
        ok = any(w in x for x in k for w in REPORTED) and any(w in x for x in k for w in MEASURED)
        add("results.json with reported + measured", ok, "results.json", required=False)
    else:
        add("results.json with reported + measured", False, "missing", required=False)
    findings = []
    for f in files:
        p = WORKSPACE / f
        if Path(f).suffix.lower() in TEXT_EXT and p.stat().st_size < 20 * 2**20:
            for lineno, kind, what in scan_text(p.read_text(encoding="utf-8", errors="replace"), []):
                findings.append(f"{f}:{lineno} {kind} {what}")
    add("No keys/tokens, emails or home folders", not findings, f"{len(findings)} findings" + (": " + "; ".join(findings[:5]) if findings else ""))
    size = sum((WORKSPACE / f).stat().st_size for f in files)
    for name, status, detail, _ in items:
        print(f"[{status}] {name}: {detail}")
    print(f"upload set: {len(files)} files, {size / 2**20:.1f} MiB")
    failed = any(s == "FAIL" for _, s, _, _ in items)
    if args.stage and not failed:
        dst = Path(args.stage).resolve()
        if dst.exists() and any(dst.iterdir()):
            print(f"--stage folder is not empty: {args.stage}", file=sys.stderr)
            return 1
        for f in files:
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(WORKSPACE / f, dst / f)
        print(f"staged {len(files)} files in {args.stage}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
