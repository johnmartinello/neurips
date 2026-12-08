"""Pre-publish PII and secret scanner for reproduction artifacts and logs.

Checks text files under the reproduction directory for:
- Hugging Face, GitHub, Modal, OpenAI, and generic API tokens
- Email addresses
- Local home-directory paths (Windows C:\\Users\\... or Unix /home/... /Users/...)

Exits with code 0 if clean, or 1 if any finding is reported.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}\b")),
    ("openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("file_uri_home", re.compile(r"file:///[A-Za-z](?:%3A|:)/Users/[^\s\"'`<>]+", re.IGNORECASE)),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`]+", re.IGNORECASE)),
    ("windows_home_fwd", re.compile(r"[A-Za-z]:/Users/[^\s\"'`]+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?:/home/|/Users/)[A-Za-z0-9._-]+")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]

SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", "upstream", ".git"}
TEXT_EXTS = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml",
    ".toml", ".log", ".sh", ".ps1", ".cfg", ".ini", ".tex", ".bib",
}


def scan_directory(
    root: Path,
    allow_emails: set[str] | None = None,
    check_local_user: bool = True,
) -> list[dict[str, str | int]]:
    allow_emails = allow_emails or set()
    active_patterns = list(PATTERNS)
    if check_local_user:
        home_user = Path.home().name
        if len(home_user) >= 4 and home_user.lower() not in {"root", "user", "runner", "workspace", "home", "admin"}:
            active_patterns.append(("local_username", re.compile(re.escape(home_user), re.IGNORECASE)))
    findings: list[dict[str, str | int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() not in TEXT_EXTS and fname not in {".gitignore", "Dockerfile"}:
                continue
            if fpath.resolve() == Path(__file__).resolve():
                continue
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(content.splitlines(), start=1):
                for kind, pat in active_patterns:
                    for match in pat.finditer(line):
                        val = match.group(0)
                        if kind == "email_address" and val.lower() in allow_emails:
                            continue
                        findings.append({
                            "file": str(fpath.relative_to(root)),
                            "line": lineno,
                            "kind": kind,
                            "snippet": val[:6] + "..." if "token" in kind or "key" in kind else val,
                        })
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan reproduction files for secrets and PII")
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()
    findings = scan_directory(Path(args.root))
    if not findings:
        print("PII/secret scan clean: 0 findings.")
        sys.exit(0)
    print(f"PII/secret scan found {len(findings)} item(s):")
    for f in findings:
        print(f"  [{f['kind']}] {f['file']}:{f['line']} -> {f['snippet']}")
    sys.exit(1)


if __name__ == "__main__":
    main()
