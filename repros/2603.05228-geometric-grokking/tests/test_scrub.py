"""Scrubbers: personal-data scan and agent-trace preparation (fixtures are built at runtime so this file has no PII)."""

import json
import subprocess
import sys
from pathlib import Path

from scrub_pii import scan_text

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
USER = "al" + "ice"
WIN_HOME = "C:" + "\\Users\\" + USER
EMAIL = USER + "@" + "example-corp" + ".com"


def test_scan_flags_secrets_emails_and_home_folders():
    text = "\n".join(["token " + "hf_" + "A" * 36, "mail " + EMAIL, "path " + WIN_HOME + "\\repo",
                      "unix /ho" + "me/" + USER + "/x"])
    kinds = sorted({k for _, k, _ in scan_text(text, [])})
    assert kinds == ["email", "home folder", "secret"]
    assert scan_text("C:" + "\\Users\\" + "Public\\x and /home/runner/y", []) == []
    assert [k for _, k, _ in scan_text("built by Zorblax", ["zorblax"])] == ["extra term"]


def test_trace_scrubber_removes_private_parts(tmp_path):
    secret_line = "CONFIDENTIAL SYSTEM INSTRUCTION LINE THAT MUST NEVER APPEAR IN THE PUBLIC TRACE OUTPUT"
    hook_line = "INJECTED REMINDER CONTEXT LINE ADDED BY THE HOST THAT MUST NOT APPEAR IN THE TRACE"
    public_line = "REPOSITORY INSTRUCTIONS LINE THAT THE AGENT ALSO READ FROM A WORKSPACE FILE WITH A TOOL"
    upstream_path = WIN_HOME + "\\session\\files\\upstream\\nb.ipynb"
    events = [
        {"type": "system.message", "data": {"content": secret_line + "\nshort", "role": "system"}},
        {"type": "instruction.update", "data": {"content": public_line}},
        {"type": "user.message", "data": {"content": "do it", "transformedContent": "do it\n<ctx>" + secret_line,
                                          "attachments": [{"type": "blob", "data": "U0VDUkVUIEJMT0I="}]}},
        {"type": "hook.start", "data": {"input": {"prompt": "do it", "transformedPrompt": "do it\n" + hook_line}}},
        {"type": "assistant.message", "data": {"content": "ok", "reasoningText": "thinking", "toolRequests": []}},
        {"type": "tool.execution_start", "data": {"toolCallId": "t1", "arguments": {"path": upstream_path}}},
        {"type": "tool.execution_complete", "data": {"toolCallId": "t1", "result": {"content": "x = 1\n" * 500}}},
        {"type": "tool.execution_start", "data": {"toolCallId": "t2", "arguments": {"command": "dir " + WIN_HOME + "\\repo"}}},
        {"type": "tool.execution_complete", "data": {"toolCallId": "t2", "result": {"content": "owner " + EMAIL + " Zorblax"}}},
        {"type": "tool.execution_complete", "data": {"toolCallId": "t3", "result": {
            "content": "import pytest\n" + "@pytest" + ".fixture\ndef f(): pass\n" + public_line}}},
        {"type": "session.binary_asset", "data": {"data": "iVBORw0KGgo=", "mimeType": "image/png"}},
    ]
    src = tmp_path / "events.jsonl"
    src.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    public = tmp_path / "instructions.md"
    public.write_text("# Notes\n" + public_line + "\n", encoding="utf-8")
    out, report = tmp_path / "out.jsonl", tmp_path / "report.json"
    r = subprocess.run([sys.executable, str(SCRIPTS / "scrub_trace.py"), "--in", str(src), "--out", str(out),
                        "--report", str(report), "--term", "Zorblax", "--public-file", str(public),
                        "--no-auto-username"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    text = out.read_text(encoding="utf-8")
    assert secret_line not in text and hook_line not in text and USER not in text and EMAIL not in text
    assert "Zorblax" not in text and "U0VDUkVUIEJMT0I=" not in text
    assert "thinking" not in text and "iVBORw0KGgo=" not in text and "x = 1" not in text
    lines = [json.loads(x) for x in text.splitlines()]
    assert len(lines) == len(events) and lines[4]["data"]["content"] == "ok"
    assert "@pytest.fixture" in lines[9]["data"]["result"]["content"]
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["verification"]["clean"] and rep["policy_counts"]["removed_upstream_file_dump"] == 1
    assert rep["verification"]["removed_text_lines_exempt_public_file"] == 1

    # Without the public file, the instructions line the agent read back counts as a leak.
    r = subprocess.run([sys.executable, str(SCRIPTS / "scrub_trace.py"), "--in", str(src), "--out", str(out),
                        "--report", str(report), "--term", "Zorblax", "--no-auto-username"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and json.loads(report.read_text(encoding="utf-8"))["verification"][
        "removed_text_lines_still_present"] == 1


def test_trace_scrubber_handles_vscode_chat_json(tmp_path):
    upstream_path = WIN_HOME + "\\session\\files\\upstream\\nb.ipynb"
    chat = {
        "responderUsername": "GitHub Copilot",
        "requesterUsername": USER,
        "initialLocation": "panel",
        "requests": [{
            "message": {"text": "check " + WIN_HOME + "\\repo and file:///c%3A/Users/" + USER + "/repo/a.py"},
            "variableData": {"variables": [{"name": "Browser Pages", "value": "https://private.internal/tab"}]},
            "response": [
                {"kind": "thinking", "value": "internal reasoning mentioning " + EMAIL},
                {"kind": "toolInvocationSerialized", "toolId": "view", "resultDetails": {
                    "input": json.dumps({"path": upstream_path}),
                    "output": [{"type": "embed", "value": "x = 1\n" * 500},
                               {"type": "embed", "value": "iVBORw0KGgo" + "A" * 600}],
                }},
                {"kind": "toolInvocationSerialized", "toolId": "powershell", "resultDetails": {
                    "input": 'python scrub.py --term "SecretCorp"',
                    "output": [{"type": "embed", "value": "OneDrive - SecretCorp Inc\\Docs and " + EMAIL}],
                }},
            ],
        }],
    }
    src, out, report = tmp_path / "chat.json", tmp_path / "chat_clean.json", tmp_path / "report.json"
    src.write_text(json.dumps(chat), encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPTS / "scrub_trace.py"), "--in", str(src), "--out", str(out),
                        "--report", str(report), "--workspace", WIN_HOME + "\\repo", "--no-auto-username"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    text = out.read_text(encoding="utf-8")
    for forbidden in (USER, EMAIL, "private.internal", "internal reasoning", "x = 1", "iVBORw0KGgo", "SecretCorp"):
        assert forbidden not in text, f"leaked {forbidden}"
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["format"] == "vscode_chat_json" and rep["verification"]["clean"]
    assert rep["policy_counts"]["removed_upstream_file_dump"] == 1
    assert rep["policy_counts"]["removed_image_bytes"] == 1
    assert rep["policy_counts"]["removed_browser_pages_attachment"] == 1
    assert rep["policy_counts"]["removed_reasoning"] == 1

