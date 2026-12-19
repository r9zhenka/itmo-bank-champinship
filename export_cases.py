"""Build a per-ticket view from local BankAgent logs. No model or network calls."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

Obj = dict[str, Any]
# Hints only. Unknown fields stay in the full response even when the schema changes.
CUSTOMER_KEYS = {
    "customer",
    "customers",
    "customerid",
    "customerprofile",
    "customerinfo",
    "client",
    "clients",
    "clientid",
    "clientprofile",
    "clientinfo",
    "profile",
    "userid",
    "fullname",
    "firstname",
    "lastname",
    "middlename",
    "phone",
    "phonenumber",
    "email",
    "birthdate",
    "dateofbirth",
    "address",
    "verificationstatus",
    "verified",
    "segment",
    "клиент",
    "профиль",
    "фио",
    "телефон",
}


def decode(value: Any) -> Any:
    """Keep plain strings intact, including numeric identifiers."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


def customer_fields(data: Any, source: str, path: tuple = ()):
    """Index labelled evidence without merging identities or inferring missing facts."""
    if isinstance(data, list):
        for index, item in enumerate(data):
            yield from customer_fields(item, source, (*path, index))
    elif isinstance(data, dict):
        for name, value in data.items():
            field = "".join(c for c in name.casefold() if c.isalnum())
            nested = decode(value)
            if field in CUSTOMER_KEYS:
                yield {"source": source, "path": [*path, name], "value": nested}
            else:
                yield from customer_fields(nested, source, (*path, name))


def read_case(path: Path) -> Obj:
    case: Obj = {
        "task": path.stem,
        "log": path.name,
        "end": None,
        "customer_fields": [],
        "dialogue": [],
        "operations": [],
        "other_parts": [],
    }
    pending: dict[str, Obj] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            event = row["event"]
            ref = {"turn": row["turn"], "line": line_number}
            if event == "assistant":
                reply = row["message"]
                if reply.get("tool_calls"):
                    for call in reply["tool_calls"]:
                        fn = call["function"]
                        op = {
                            **ref,
                            "id": call["id"],
                            "tool": fn["name"],
                            "arguments": decode(fn["arguments"]),
                        }
                        pending[call["id"]] = op
                        case["operations"].append(op)
                elif reply.get("content"):
                    case["dialogue"].append({**ref, "role": "agent", "text": reply["content"]})
                continue
            if event == "end":
                case["end"] = row["reason"]
                message = row["last_message"]
                # A local failure or cancellation repeats a previously recorded message.
                if not any(p.get("data", {}).get("kind") == "run_end" for p in message["parts"]):
                    continue
            elif event == "platform":
                message = row["message"]
            else:
                continue

            fields = case["customer_fields"]
            if "metadata" in message:
                fields.extend(customer_fields(message["metadata"], f"line {line_number} metadata"))
            for part in message["parts"]:
                if part["kind"] == "text":
                    case["dialogue"].append({**ref, "role": "customer", "text": part["text"]})
                    continue
                data = part.get("data", {})
                kind = data.get("kind")
                if kind == "run_setup":
                    case["setup"] = data
                    # Tool definitions and example arguments are not customer records.
                    context = {k: v for k, v in data.items() if k not in ("tools", "rules")}
                    fields.extend(customer_fields(context, "setup"))
                elif kind == "tool_results":
                    for item in data["results"]:
                        call_id = item["call_id"]
                        op = pending.pop(call_id, None)
                        if op is None:
                            op = {"id": call_id, "tool": None}
                            case["operations"].append(op)
                        result = decode(item["content"])
                        op.update(result=result, result_line=line_number)
                        source = f"line {line_number} tool {call_id}"
                        fields.extend(customer_fields(result, source))
                elif kind != "run_end":
                    case["other_parts"].append({**ref, "part": part})
                    fields.extend(customer_fields(data, f"line {line_number} data"))
    return case


def export_case(path: Path) -> Path:
    case = read_case(path)
    output = path.with_suffix(".case.json")
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(case, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Run directory or one task_N.jsonl")
    target = parser.parse_args().path
    files = sorted(target.glob("task_*.jsonl")) if target.is_dir() else [target]
    if not files or any(p.suffix != ".jsonl" or not p.is_file() for p in files):
        parser.error("Expected a directory with task_*.jsonl or a task log")
    for path in files:
        print(export_case(path))
