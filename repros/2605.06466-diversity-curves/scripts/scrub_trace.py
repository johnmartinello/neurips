"""Recursively scrub PII, local home paths, emails, and tokens from an exported JSON agent trace.

Preserves valid JSON structure and all technical experiment content while removing:
- Windows, Unix, and file:// URL-encoded home-directory paths
- Local OS username (detected dynamically via `Path.home().name`) and any extra `--redact-term` values
- Email addresses
- API keys / access tokens (HF, GitHub, Modal, OpenAI/generic `sk-`)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Generic path patterns (no hardcoded personal identifiers)
REPO_URI_RE = re.compile(
    r"file:///[A-Za-z](?:%3A|:)/Users/[^/\"'\s<>]+(?:/[^/\"'\s<>]+)*?/neurips(?=/|\"|'|\s|$|[)\],}])",
    re.IGNORECASE,
)
HOME_URI_RE = re.compile(
    r"file:///[A-Za-z](?:%3A|:)/Users/[^/\"'\s<>]+",
    re.IGNORECASE,
)
WIN_REPO_FWD_RE = re.compile(
    r"/?[A-Za-z]:/Users/[^/\"'\s<>\\]+(?:/[^/\"'\s<>\\]+)*?/neurips(?=/|\"|'|\s|$|[)\],}:])",
    re.IGNORECASE,
)
WIN_REPO_BS_RE = re.compile(
    r"[A-Za-z]:\\Users\\[^\\\"'\s<>]+(?:\\[^\\\"'\s<>]+)*?\\neurips(?=\\|\"|'|\s|$|[)\],}:])",
    re.IGNORECASE,
)
WIN_HOME_FWD_RE = re.compile(
    r"/?[A-Za-z]:/Users/[^/\"'\s<>\\)\],}:]+",
    re.IGNORECASE,
)
WIN_HOME_BS_RE = re.compile(
    r"[A-Za-z]:\\Users\\[^\\\"'\s<>)\],}:]+",
    re.IGNORECASE,
)
UNIX_HOME_RE = re.compile(
    r"(?:/home/|/Users/)[A-Za-z0-9._-]+",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{20,}|(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}|(?:ak|as)-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,})\b"
)


def scrub_text(
    text: str,
    extra_terms: list[str] | None = None,
    counts: Counter | None = None,
) -> str:
    """Apply ordered PII redactions to a single string."""
    if counts is None:
        counts = Counter()

    rules: list[tuple[str, re.Pattern[str], str]] = [
        ("tokens", TOKEN_RE, "<REDACTED_TOKEN>"),
        ("repo_uri", REPO_URI_RE, "file:///<WORKSPACE>"),
        ("home_uri", HOME_URI_RE, "file:///<HOME>"),
        ("win_repo_fwd", WIN_REPO_FWD_RE, "<WORKSPACE>"),
        ("win_repo_bs", WIN_REPO_BS_RE, "<WORKSPACE>"),
        ("win_home_fwd", WIN_HOME_FWD_RE, "<HOME>"),
        ("win_home_bs", WIN_HOME_BS_RE, "<HOME>"),
        ("unix_home", UNIX_HOME_RE, "<HOME>"),
        ("email", EMAIL_RE, "<REDACTED_EMAIL>"),
    ]
    out = text
    for name, pat, repl in rules:
        out, n = pat.subn(repl, out)
        if n:
            counts[name] += n

    for term in extra_terms or []:
        if not term:
            continue
        pat = re.compile(re.escape(term), re.IGNORECASE)
        out, n = pat.subn("<REDACTED_USER>", out)
        if n:
            counts["extra_term"] += n

    return out


def scrub_json_obj(
    obj: Any,
    extra_terms: list[str] | None = None,
    counts: Counter | None = None,
) -> Any:
    """Recursively scrub all string values (and dict keys) inside a JSON-compatible object."""
    if counts is None:
        counts = Counter()
    if isinstance(obj, str):
        return scrub_text(obj, extra_terms=extra_terms, counts=counts)
    if isinstance(obj, list):
        return [scrub_json_obj(item, extra_terms=extra_terms, counts=counts) for item in obj]
    if isinstance(obj, dict):
        return {
            scrub_text(k, extra_terms=extra_terms, counts=counts) if isinstance(k, str) else k:
            scrub_json_obj(v, extra_terms=extra_terms, counts=counts)
            for k, v in obj.items()
        }
    return obj


def detect_local_username() -> str | None:
    """Return the local home directory leaf name if it looks like a real user account."""
    name = Path.home().name
    if len(name) >= 4 and name.lower() not in {"root", "user", "runner", "workspace", "home", "admin"}:
        return name
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrub PII, local paths, emails, and tokens from a JSON trace")
    parser.add_argument("input", type=Path, help="Path to input JSON trace")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (defaults to overwriting input)")
    parser.add_argument("--redact-term", action="append", default=[], help="Additional case-insensitive literal term to redact")
    parser.add_argument("--no-auto-username", action="store_true", help="Do not automatically redact local Path.home().name")
    args = parser.parse_args()

    extra_terms = list(args.redact_term)
    if not args.no_auto_username:
        local_user = detect_local_username()
        if local_user and local_user.lower() not in {t.lower() for t in extra_terms}:
            extra_terms.append(local_user)

    data = json.loads(args.input.read_text(encoding="utf-8"))
    counts: Counter = Counter()
    scrubbed = scrub_json_obj(data, extra_terms=extra_terms, counts=counts)

    out_path = args.output or args.input
    out_path.write_text(json.dumps(scrubbed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Scrubbed trace written to {out_path.name} ({out_path.stat().st_size} bytes)")
    for k, v in sorted(counts.items()):
        print(f"  redacted {k}: {v}")


if __name__ == "__main__":
    main()
