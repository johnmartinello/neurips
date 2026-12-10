"""Prepare an agent session trace (JSONL events or VS Code Chat JSON export) for publication.

    python scripts/scrub_trace.py --in <events.jsonl|chat.json> --out traces/session.jsonl --report traces/scrub_report.json \
        [--workspace <repo path>] [--session-dir <session folder>] [--term WORD ...]

Removed (each replaced by a short placeholder so the event/turn sequence stays intact):
* system prompts (system.message) and custom instructions (instruction.update);
* injected context added to user messages and hook prompts (including IDE context/browser-tab attachments), and model reasoning;
* image bytes (binary assets and base64 image tool results) and tool-schema descriptions (tool names are kept);
* tool results that displayed files of the authors' repository verbatim (it has no LICENSE file): their content is
  replaced by a pointer to the same file at the pinned commit.
Then every string is scrubbed: access tokens, the repository and session paths (including file:/// and %3A URIs),
home folders, corporate OneDrive org paths, CLI --term arguments, email addresses, the local account name and any
--term values. The report lists counts only, never the redacted text. A final pass checks that no line of any
removed system/instruction text, no home folder, email, token or term remains. Lines that also occur in a
--public-file (a repository file the agent read with its tools) are not counted as leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

UPSTREAM_URL = "https://github.com/AlperYildirim1/geometric-grokking/tree/a73f13ec9c5b5af6b8abee796956b0a52927e76a"
TOKEN_RE = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}|"
                      r"(?:ak|as)-[A-Za-z0-9]{16,}|sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35})\b")
WIN_HOME_RE = re.compile(r"(?i)\b[a-z](?::|%3a)(?:\\+|/+)users(?:\\+|/+)[^\\/\s\"'<>|*?:]+")
URI_HOME_RE = re.compile(r"(?i)file:/+[a-z](?:%3a|:)/users/[^/\s\"'<>]+")
UNIX_HOME_RE = re.compile(r"(?:/home|/Users)/(?!(?:runner|user|ubuntu|app|root|jovyan|vscode|codespace)/)[A-Za-z0-9._-]{2,}")
ONEDRIVE_ORG_RE = re.compile(r"(?i)OneDrive(?:%20|\s)*-(?:%20|\s)*[^\\/\r\n\"'<>|]+")
TERM_ARG_RE = re.compile(r'(--(?:redact-)?term(?:=|\s+))(?:"[^"]*"|\'[^\']*\'|[^\s;&|]+)')
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(r"(?i)@users\.noreply\.github\.com$|^noreply@|^no-reply@")
UPSTREAM_MARKERS = ("files\\upstream", "files/upstream", "files\\\\upstream", "uniform_lr_sweep.txt")
MIN_UPSTREAM_DUMP = 2000
IMAGE_B64_PREFIXES = ("iVBORw0KGgo", "/9j/", "UklGR", "data:image/")


def path_variants(path: str) -> list[str]:
    p = path.rstrip("\\/")
    fwd = p.replace("\\", "/")
    out = {p, fwd, p.replace("\\", "\\\\"), "/" + fwd}
    if len(fwd) >= 2 and fwd[1] == ":":
        enc_hi = fwd[0] + "%3A" + fwd[2:]
        enc_lo = fwd[0] + "%3a" + fwd[2:]
        out |= {enc_hi, enc_lo, "file:///" + fwd, "file:///" + enc_hi, "file:///" + enc_lo}
    out |= {v.lower() for v in list(out)}
    # Also include uppercase/lowercase drive-letter variants for Windows paths
    extra = set()
    for v in out:
        if len(v) >= 2 and v[1] in (":", "%"):
            extra.add(v[0].upper() + v[1:])
            extra.add(v[0].lower() + v[1:])
        elif v.startswith("file:///") and len(v) >= 10:
            extra.add("file:///" + v[8].upper() + v[9:])
            extra.add("file:///" + v[8].lower() + v[9:])
    out |= extra
    return sorted(out, key=len, reverse=True)


class Scrubber:
    def __init__(self, workspace: str | None, session_dir: str | None, terms: list[str]):
        self.counts: Counter = Counter()
        self.literals: list[tuple[str, str, str]] = []
        for label, path in (("<SESSION_DIR>", session_dir), ("<WORKSPACE>", workspace)):
            if path:
                self.literals += [(v, label, "path:" + label) for v in path_variants(path)]
        self.terms = [t for t in terms if t]
        self.term_res = [re.compile(re.escape(t), re.IGNORECASE) for t in self.terms]

    def text(self, s: str) -> str:
        out, n = TOKEN_RE.subn("<REDACTED_TOKEN>", s)
        self.counts["token"] += n
        for lit, label, key in self.literals:
            if lit in out:
                self.counts[key] += out.count(lit)
                out = out.replace(lit, label)
        for rx, label, key in ((URI_HOME_RE, "file:///<HOME>", "home_uri"), (WIN_HOME_RE, "<HOME>", "home_windows"),
                               (UNIX_HOME_RE, "<HOME>", "home_unix"),
                               (ONEDRIVE_ORG_RE, "<REDACTED_ONEDRIVE>", "onedrive_org")):
            out, n = rx.subn(label, out)
            self.counts[key] += n
        out, n = TERM_ARG_RE.subn(r'\1"<REDACTED>"', out)
        self.counts["term_cli_arg"] += n

        def _email(m: re.Match) -> str:
            if EMAIL_OK.search(m.group(0)):
                return m.group(0)
            self.counts["email"] += 1
            return "<REDACTED_EMAIL>"

        out = EMAIL_RE.sub(_email, out)
        for rx in self.term_res:
            out, n = rx.subn("<REDACTED>", out)
            self.counts["term"] += n
        return out

    def obj(self, o: Any) -> Any:
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, list):
            return [self.obj(x) for x in o]
        if isinstance(o, dict):
            return {(self.text(k) if isinstance(k, str) else k): self.obj(v) for k, v in o.items()}
        return o


def _set(d: dict, path: tuple[str, ...], value: Any, counts: Counter, key: str) -> None:
    cur = d
    for p in path[:-1]:
        cur = cur.get(p) if isinstance(cur, dict) else None
        if cur is None:
            return
    if isinstance(cur, dict) and path[-1] in cur:
        cur[path[-1]] = value
        counts[key] += 1


def apply_policy(ev: dict, upstream_calls: set[str], counts: Counter, removed_texts: list[str]) -> dict:
    t = ev.get("type", "")
    d = ev.get("data")
    if not isinstance(d, dict):
        return ev
    if t == "system.message":
        if isinstance(d.get("content"), str):
            removed_texts.append(d["content"])
        _set(ev, ("data", "content"), "[removed: system prompt]", counts, "removed_system_prompt")
        _set(ev, ("data", "metadata"), {}, counts, "removed_system_metadata")
    elif t == "instruction.update":
        if isinstance(d.get("content"), str):
            removed_texts.append(d["content"])
        for k in ("content", "fallback"):
            _set(ev, ("data", k), "[removed: custom instructions]", counts, "removed_instructions")
    elif t == "user.message":
        if isinstance(d.get("transformedContent"), str):
            removed_texts.append(d["transformedContent"].replace(d.get("content") or "\0", ""))
        _set(ev, ("data", "transformedContent"), "[removed: injected context; see content]", counts, "removed_injected_context")
        # IDE context attachments are base64 blobs, which the string scrubbers cannot inspect.
        for a in d.get("attachments") or []:
            if isinstance(a, dict) and a.get("type") == "blob" and a.get("data"):
                a["data"] = "[removed: IDE context attachment]"
                counts["removed_attachment_blob"] += 1
    elif t == "assistant.message":
        for k in ("reasoningOpaque", "reasoningText", "reasoningBlocks"):
            _set(ev, ("data", k), "[removed: model reasoning]", counts, "removed_reasoning")
    elif t == "hook.start":
        inp = d.get("input")
        if isinstance(inp, dict) and isinstance(inp.get("transformedPrompt"), str):
            removed_texts.append(inp["transformedPrompt"].replace(inp.get("prompt") or "\0", ""))
        for k in ("prompt", "initialPrompt", "transformedPrompt"):
            _set(ev, ("data", "input", k), "[removed]", counts, "removed_hook_prompt")
    elif t == "hook.end":
        out = d.get("output")
        if isinstance(out, dict) and isinstance(out.get("additionalContext"), str):
            removed_texts.append(out["additionalContext"])
        _set(ev, ("data", "output", "additionalContext"), "[removed]", counts, "removed_hook_context")
    elif t == "session.tool_baseline":
        tools = d.get("tools")
        if isinstance(tools, list):
            d["tools"] = [x.get("name") if isinstance(x, dict) else x for x in tools]
            counts["tool_schemas_reduced_to_names"] += 1
    elif t == "session.binary_asset":
        _set(ev, ("data", "data"), "", counts, "removed_image_bytes")
    elif t == "tool.execution_complete":
        res = d.get("result")
        if isinstance(res, dict):
            if res.get("binaryResultsForLlm"):
                res["binaryResultsForLlm"] = []
                counts["removed_image_bytes"] += 1
            if d.get("toolCallId") in upstream_calls and len(str(res.get("content", ""))) >= MIN_UPSTREAM_DUMP:
                note = (f"[removed: verbatim content of the authors' repository files, which has no LICENSE file. "
                        f"See the same files at the pinned commit: {UPSTREAM_URL}]")
                res["content"] = note
                if "detailedContent" in res:
                    res["detailedContent"] = note
                counts["removed_upstream_file_dump"] += 1
    return ev


def upstream_tool_calls(events: list[dict]) -> set[str]:
    ids = set()
    for ev in events:
        if ev.get("type") == "tool.execution_start":
            args = json.dumps(ev.get("data", {}).get("arguments", {}))
            if any(m.replace("\\", "\\\\") in args or m in args for m in UPSTREAM_MARKERS):
                ids.add(ev["data"].get("toolCallId"))
    return ids


def _strings(o: Any):
    if isinstance(o, str):
        yield o
    elif isinstance(o, list):
        for x in o:
            yield from _strings(x)
    elif isinstance(o, dict):
        for k, v in o.items():
            if isinstance(k, str):
                yield k
            yield from _strings(v)


def apply_vscode_chat_policy(doc: dict, counts: Counter) -> dict:
    """Apply the same privacy and upstream-license redactions to a VS Code Chat JSON export."""
    if isinstance(doc.get("requesterUsername"), str):
        doc["requesterUsername"] = "<REDACTED>"
        counts["redacted_requester_username"] += 1
    for req in doc.get("requests") or []:
        if not isinstance(req, dict):
            continue
        vd = req.get("variableData")
        if isinstance(vd, dict):
            for var in vd.get("variables") or []:
                if isinstance(var, dict) and var.get("name") == "Browser Pages":
                    var["value"] = "[removed: IDE browser-tab attachment]"
                    counts["removed_browser_pages_attachment"] += 1
        for part in req.get("response") or []:
            if not isinstance(part, dict):
                continue
            kind = part.get("kind")
            if kind == "thinking":
                if isinstance(part.get("value"), str):
                    part["value"] = "[removed: model reasoning]"
                    counts["removed_reasoning"] += 1
            elif kind == "toolInvocationSerialized":
                rd = part.get("resultDetails")
                if not isinstance(rd, dict):
                    continue
                inp = str(rd.get("input", ""))
                is_upstream = any(m.replace("\\", "\\\\") in inp or m in inp for m in UPSTREAM_MARKERS)
                outs = rd.get("output")
                if isinstance(outs, list):
                    for o in outs:
                        if not isinstance(o, dict):
                            continue
                        val = o.get("value")
                        if not isinstance(val, str):
                            continue
                        if o.get("type") == "image" or (len(val) >= 500 and val.startswith(IMAGE_B64_PREFIXES)):
                            o["value"] = "[removed: image bytes]"
                            counts["removed_image_bytes"] += 1
                        elif is_upstream and len(val) >= MIN_UPSTREAM_DUMP:
                            o["value"] = (f"[removed: verbatim content of the authors' repository files, which has no LICENSE file. "
                                          f"See the same files at the pinned commit: {UPSTREAM_URL}]")
                            counts["removed_upstream_file_dump"] += 1
    return doc


def verify(out_objs: list[Any], removed_texts: list[str], scrubber: Scrubber,
           public_lines: frozenset[str] = frozenset()) -> dict[str, Any]:
    # Check decoded strings: in the JSON text, an escaped newline before "@decorator" looks like an email address.
    blob = "\n".join(s for obj in out_objs for s in _strings(obj))
    leaks: list[str] = []
    seen = set()
    exempt = 0
    for txt in removed_texts:
        for line in txt.splitlines():
            s = line.strip()
            if len(s) >= 60 and s not in seen:
                seen.add(s)
                if s in public_lines:
                    exempt += 1
                elif s in blob:
                    leaks.append(hashlib.sha256(s.encode()).hexdigest()[:12])
    remaining = {
        "tokens": len(TOKEN_RE.findall(blob)),
        "home_windows": len(WIN_HOME_RE.findall(blob)),
        "home_uri": len(URI_HOME_RE.findall(blob)),
        "home_unix": len(UNIX_HOME_RE.findall(blob)),
        "onedrive_org": len(ONEDRIVE_ORG_RE.findall(blob)),
        "emails": sum(1 for e in EMAIL_RE.findall(blob) if not EMAIL_OK.search(e)),
        "terms": sum(len(rx.findall(blob)) for rx in scrubber.term_res),
    }
    return {"removed_text_lines_checked": len(seen), "removed_text_lines_exempt_public_file": exempt,
            "removed_text_lines_still_present": len(leaks),
            "removed_text_line_hashes_present": leaks, "remaining_matches": remaining,
            "clean": not leaks and not any(remaining.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--workspace", default=None, help="repository path to replace with <WORKSPACE>")
    ap.add_argument("--session-dir", default=None, help="agent session folder to replace with <SESSION_DIR>")
    ap.add_argument("--term", action="append", default=[], help="literal term to redact (case-insensitive)")
    ap.add_argument("--public-file", action="append", default=[],
                    help="repository file the agent read with tools; its lines are not counted as leaked instructions")
    ap.add_argument("--no-auto-username", action="store_true")
    args = ap.parse_args()

    terms = list(args.term)
    home = Path.home().name
    if not args.no_auto_username and len(home) >= 4 and home.lower() not in {"root", "user", "runner", "app"}:
        terms.append(home)
    raw_text = Path(args.inp).read_text(encoding="utf-8", errors="replace")
    counts: Counter = Counter()
    removed: list[str] = []
    scrubber = Scrubber(args.workspace, args.session_dir, terms)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Auto-detect single-object VS Code Chat JSON export vs JSONL event stream.
    parsed_doc = None
    try:
        candidate = json.loads(raw_text)
        if isinstance(candidate, dict) and isinstance(candidate.get("requests"), list):
            parsed_doc = candidate
    except json.JSONDecodeError:
        pass

    if parsed_doc is not None:
        doc = scrubber.obj(apply_vscode_chat_policy(parsed_doc, counts))
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        out_objs = [doc]
        kind_meta = {"format": "vscode_chat_json", "requests": len(doc.get("requests", []))}
    else:
        events = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
        calls = upstream_tool_calls(events)
        out_objs = []
        out_lines = []
        for ev in events:
            ev = scrubber.obj(apply_policy(ev, calls, counts, removed))
            out_objs.append(ev)
            out_lines.append(json.dumps(ev, ensure_ascii=False))
        Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
        kind_meta = {"format": "jsonl", "events": len(events), "event_types": dict(Counter(e.get("type") for e in events))}

    public_lines = frozenset(line.strip() for f in args.public_file
                             for line in Path(f).read_text(encoding="utf-8").splitlines())
    check = verify(out_objs, removed, scrubber, public_lines)
    report = {**kind_meta, "policy_counts": dict(counts), "string_redactions": dict(scrubber.counts), "extra_terms": len(terms),
              "public_files": [Path(f).name for f in args.public_file],
              "verification": check, "output_bytes": os.path.getsize(args.out)}
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({**{k: v for k, v in kind_meta.items() if k != "event_types"}, "clean": check["clean"],
                      "remaining": check["remaining_matches"], "removed_lines_present": check["removed_text_lines_still_present"]}))
    return 0 if check["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
