"""Scan the files that would be published for secrets and personal data (mirrors the submission form's checks).

    python scripts/scrub_pii.py                     # scan this reproduction directory
    python scripts/scrub_pii.py --root explainer    # scan another folder
    python scripts/scrub_pii.py --term SOMENAME     # also flag literal terms (never written to disk)

Extra terms can also come from the SCRUB_EXTRA_TERMS environment variable (comma-separated). When run on the host
the local account name is added automatically. Exit code 1 if anything is found.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent

TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".log", ".csv", ".tsv",
            ".ipynb", ".html", ".js", ".mjs", ".css", ".cfg", ".ini", ""}
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", "upstream", ".git", "node_modules"}
SKIP_GLOBS = ("traces/*_raw*", "traces/*.raw.*", "artifacts/**", "open_artifact/weights/**")
MAX_BYTES = 50 * 2**20

SECRET_RES = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr|github_pat)_[A-Za-z0-9_]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("W&B key", re.compile(r"(?i)wandb[_-]?api[_-]?key\W{1,4}[0-9a-f]{40}\b")),
    ("Modal token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}\b")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(r"(?i)@(?:example\.(?:com|org)|users\.noreply\.github\.com|noreply\.)|^noreply@|^no-reply@")
HOME_RE = re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]{2,})/")
WIN_HOME_RE = re.compile(r"(?i)\b[a-z]:(?:\\{1,2}|/)users(?:\\{1,2}|/)([A-Za-z0-9._-]{2,})")
HOME_OK = {"runner", "user", "ubuntu", "app", "root", "jovyan", "vscode", "codespace", "me", "username", "you",
           "public", "default"}


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        rp = p.relative_to(root).as_posix()
        if any(Path(rp).match(g) for g in SKIP_GLOBS) or rp.startswith(("artifacts/", "open_artifact/weights/")):
            continue
        if p.suffix.lower() in TEXT_EXT and p.stat().st_size <= MAX_BYTES:
            yield p


def default_terms() -> list[str]:
    terms = [t.strip() for t in os.environ.get("SCRUB_EXTRA_TERMS", "").split(",") if t.strip()]
    home = Path.home().name
    if os.name == "nt" and len(home) >= 4 and home.lower() not in HOME_OK:
        terms.append(home)
    return terms


def scan_text(text: str, terms: list[str]) -> list[tuple[int, str, str]]:
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for name, rx in SECRET_RES:
            if rx.search(line):
                findings.append((lineno, "secret", name))
        for e in EMAIL_RE.findall(line):
            if not EMAIL_OK.search(e) and not re.search(r"\.(png|jpe?g|gif|svg|webp)$", e, re.I):
                findings.append((lineno, "email", e[:2] + "***"))
        for h in HOME_RE.findall(line) + WIN_HOME_RE.findall(line):
            if h.lower() not in HOME_OK:
                findings.append((lineno, "home folder", h[:2] + "***"))
        low = line.lower()
        for t in terms:
            if t.lower() in low:
                findings.append((lineno, "extra term", t[:2] + "***"))
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--term", action="append", default=[])
    args = ap.parse_args()
    root = (WORKSPACE / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)
    terms = args.term + default_terms()
    total, files = 0, 0
    for p in iter_files(root):
        files += 1
        for lineno, kind, what in scan_text(p.read_text(encoding="utf-8", errors="replace"), terms):
            total += 1
            print(f"{p.relative_to(root).as_posix()}:{lineno}: {kind}: {what}")
    print(f"scrub_pii: {files} text files scanned under {root.name or '.'}, {total} finding(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
