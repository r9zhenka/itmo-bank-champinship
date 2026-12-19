"""Derive local cases from actual protocol records, without model inference."""

import json
from pathlib import Path

from client import end_message, opening_message, results_message

from export_cases import export_case


def save(path: Path, rows: list[dict]) -> dict:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = path.read_bytes()
    target = export_case(path)
    assert target.name == "task_1.case.json"
    assert target.stat().st_mode & 0o077 == 0
    assert original == path.read_bytes()
    return json.loads(target.read_text())


def test_field_sources_and_final_results(tmp_path):
    opening = opening_message("My phone is 000")
    setup = opening["parts"][0]["data"]
    setup["context"] = {"client_id": "007"}
    setup["tools"][0]["function"]["parameters"]["properties"]["phone"] = {"type": "string"}
    opening["metadata"] = {"segment": "standard"}
    file = {"kind": "file", "file": {"uri": "https://example.invalid/document"}}
    opening["parts"].append(file)
    calls = [
        {"id": k, "function": {"name": k, "arguments": '{"customer_id":"guess"}'}}
        for k in ("profile", "ticket")
    ]
    profile = {"profile": {"id": "007", "name": "Demo"}, "custom_field": 42}
    last = end_message("done", {"profile": json.dumps(profile)})
    rows = [
        {"event": "platform", "turn": 0, "message": opening},
        {"event": "assistant", "turn": 0, "message": {"tool_calls": calls}},
        {"event": "platform", "turn": 1, "message": results_message({"ticket": "00017"})},
        {"event": "assistant", "turn": 1, "message": {"content": "You are verified"}},
        {"event": "end", "turn": 2, "reason": "done", "last_message": last},
    ]
    case = save(tmp_path / "task_1.jsonl", rows)
    assert [field["value"] for field in case["customer_fields"]] == [
        "standard",
        "007",
        profile["profile"],
    ]
    assert case["customer_fields"][-1]["source"] == "line 5 tool profile"
    assert case["operations"][0]["result"] == profile
    assert case["operations"][1]["result"] == "00017"
    assert case["other_parts"][0]["part"] == file
    assert [item["role"] for item in case["dialogue"]] == ["customer", "agent"]


def test_failure_does_not_duplicate_message(tmp_path):
    message = opening_message()
    rows = [
        {"event": "platform", "turn": 0, "message": message},
        {"event": "end", "turn": 0, "reason": "failed", "last_message": message},
    ]
    case = save(tmp_path / "task_1.jsonl", rows)
    assert case["end"] == "failed"
    assert len(case["dialogue"]) == 1
    assert case["customer_fields"] == []
