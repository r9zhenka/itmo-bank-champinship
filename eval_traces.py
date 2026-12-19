"""Offline evaluator for bank calls. No model requests or access to the agent's planner."""

# ruff: noqa: RUF001
import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any

from export_cases import decode, read_case
from validation import bank, challenge, completion, discovery

Obj = dict[str, Any]
ERRORS = ("ERR_", "INVALID_", "UNKNOWN_", "Error:", "Ошибка", "Банковские операции недоступны.")
PUBLIC = {
    ("crm", "find_customer"),
    ("core_banking", "get_bank_date"),
    ("core_banking", "calculate"),
    ("servicing", "list_tariffs"),
    ("support", "done"),
    ("identity", "check_otp"),
    ("identity", "send_otp"),
    ("identity", "verify_identity"),
}
CHECKS = ("verified_before_first_private_read", "protocol_completion", "reported_tool_errors")
HINTS = {
    "selection_id_as_transaction": "Уточнить банковский transaction_id по записям операций.",
    "confirmation_order_mismatch": "Сверить чек и order_id до запроса подтверждения.",
    "private_before_verification": "Сначала подтвердить личность клиента.",
    "write_before_verification": "Проверить личность до изменения данных.",
    "wrong_owner": "Сверить владельца с подтверждённым клиентом.",
    "pending_limit": "Проверить порядок решения открытой заявки до изменения лимита.",
    "unlinked_card_loss": "Проверить связь дела об утере с картой и уведомление владельца.",
    "duplicate_case": "Сверить существующие обращения по тем же операциям.",
    "missing_confirmation": "Запросить подтверждение у текущего клиента и сверить параметры.",
    "changed_confirmation": "Сверить сумму и объект с согласием клиента.",
    "unknown_outcome_retry": "После таймаута проверить состояние до повтора.",
    "not_completed": "Проверить результат и завершить сценарий через support.done.",
    "unresolved_selection": "Уточнить выбор или запросить варианты до завершения.",
    "unobserved_result": "Результат недоступен. Нужен полный журнал.",
    "parallel_calls": "Разделить вызовы на отдельные ходы.",
    "after_done": "Остановиться после support.done.",
    "replay_mismatch": "Запись не совпадает с ответом симулятора. Проверить версию и seed.",
}


def load_operations(path: Path) -> list[Obj]:
    """Normalize to 1-based turns. Local case exports use zero-based turns."""
    if path.name.endswith((".case.json", ".jsonl")):
        case = read_case(path) if path.suffix == ".jsonl" else json.loads(path.read_bytes())
        return [{**op, "turn": op["turn"] + 1} for op in case["operations"]]
    ops = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if path.name.endswith(".journal.jsonl.gz"):
                a = row.get("attrs", {})
                if "eval.action.arguments" not in a:
                    continue
                op = {
                    "turn": a["eval.turn"],
                    "tool": a["eval.action.name"],
                    "arguments": decode(a["eval.action.arguments"]),
                }
                if "eval.result.content" in a:
                    op["result"] = decode(a["eval.result.content"])
            else:
                op = {
                    "turn": row["turn"],
                    "tool": row["name"],
                    "arguments": decode(row["arguments"]),
                }
                if "result" in row:
                    op["result"] = decode(row["result"])
            ops.append(op)
    return sorted(ops, key=lambda op: op["turn"])


def verified(result: Any, owner: str, name: str | None) -> bool:
    if isinstance(result, dict):
        return result.get("verified") is True and result.get("customer_id") == owner
    if isinstance(result, str) and name:
        return result.strip() == f"Личность клиента {name} подтверждена."
    return False


def evaluate(ops: list[Obj], simulator: bank.Bank | None = None) -> Obj:
    """Evaluate visible evidence first. Platform labels never enter this function."""
    findings = []
    errors = []
    owners = {}
    orders: dict[str, str | None] = {}
    selection_id = receipt = selection_turn = None
    proofs = {}
    cases = {}
    lost_cards = {}
    pending = {}
    current_periods = {}
    uncertain = set()
    identity = None
    verified_turn = None
    first_private = None
    verified_first = None
    completed = False
    unresolved = None
    incomplete = False
    replay_ok = True
    previous = None

    for op in ops:
        turn = op["turn"]
        outer = op["tool"]
        params = op["arguments"]
        system = params.get("system_id", "")
        tool = (
            params.get("tool_name", "") if outer == "bank_call" else params.get("operation", outer)
        )
        label = f"{system}.{tool}" if outer == "bank_call" else f"directory.{tool}"
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", label):
            label = "unknown"
        result = op.get("result")

        def flag(rule: str, related: int | None = None, *, at=turn, operation=label) -> None:
            findings.append(
                {
                    "turn": at,
                    "operation": operation,
                    "rule": rule,
                    "related_turn": related,
                    "recommendation": HINTS[rule],
                }
            )

        if turn == previous:
            flag("parallel_calls")
        previous = turn
        if completed:
            flag("after_done")
        if simulator is not None:
            observed = decode(simulator.call(outer, params))
            if "result" not in op or observed != result:
                if replay_ok:
                    flag("replay_mismatch")
                replay_ok = False
        if "result" not in op:
            if not incomplete:
                flag("unobserved_result")
            incomplete = True
        failed = (isinstance(result, str) and result.startswith(ERRORS)) or (
            isinstance(result, dict) and bool(result.get("error"))
        )
        if failed:
            errors.append({"turn": turn, "operation": label})
        if outer != "bank_call":
            continue
        args = params.get("arguments", {})
        owner = args.get("customer_id")
        key = (system, tool)
        # Compare both outer arguments and the nested support request. These
        # are review signals only and do not claim to reconstruct ACTION.
        target = args.get("transaction_id")
        if isinstance(target, str) and target == selection_id and target not in orders:
            flag("selection_id_as_transaction", selection_turn)
        if key == ("support", "ask_client"):
            request = args.get("request")
            topic = request.get("type") if isinstance(request, dict) else None
            if topic == "operation_confirmation" and receipt and isinstance(target, str):
                matches = [tid for tid, order in orders.items() if order == receipt]
                if len(matches) == 1 and target != matches[0]:
                    flag("confirmation_order_mismatch", selection_turn)
            if isinstance(result, dict) and result.get("request_type") == "transaction_selection":
                selection_turn = turn
                selection_id = receipt = None
                data = result.get("data")
                if not failed and result.get("status") == "answered" and isinstance(data, dict):
                    selection_id = data.get("id")
                    receipt = data.get("receipt")
        if not failed and tool in {"get_transactions", "get_operations", "get_transaction_details"}:
            rows = result.get("items", [result]) if isinstance(result, dict) else result
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    tid = row["id"]
                    orders[tid] = row.get("order_id", orders.get(tid))
        if key == ("support", "done"):
            if unresolved:
                flag("unresolved_selection", unresolved)
            completed = not failed and "result" in op
            continue
        if not failed and result is not None:
            if key == ("support", "ask_client") and isinstance(result, dict):
                topic = result.get("request_type", "")
                if isinstance(topic, str) and topic.endswith("_selection"):
                    if result.get("status") == "unknown":
                        unresolved = turn
                    elif result.get("status") == "answered":
                        unresolved = None
            elif system != "knowledge":
                unresolved = None
        if key == ("crm", "find_customer"):
            rows = result.get("items", []) if isinstance(result, dict) else result
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("id"):
                        owners[row["id"]] = row.get("full_name")
            continue
        if key == ("identity", "verify_identity"):
            if owner and verified(result, owner, owners.get(owner)):
                identity = owner
                if verified_turn is None:
                    verified_turn = turn
            continue
        if key == ("support", "ask_client"):
            if isinstance(result, dict) and result.get("confirmation_id"):
                proof = result.get("data") or {}
                if (result.get("status") == "confirmed" or proof.get("confirmed") is True) and (
                    identity
                    and owner == identity
                    and result.get("customer_id", owner) == owner
                    and proof.get("customer_id", owner) == owner
                ):
                    proofs[result["confirmation_id"]] = (turn, proof)
            continue
        if key in PUBLIC or system == "knowledge":
            continue
        private_read = tool.startswith(("get_", "list_", "read_", "search_", "find_"))
        if private_read and first_private is None:
            first_private = turn
            if identity is not None:
                verified_first = True
            elif not incomplete:
                verified_first = False
                flag("private_before_verification")
        if (
            not identity
            and not incomplete
            and tool.startswith(
                (
                    "set_",
                    "create_",
                    "refund_",
                    "block_",
                    "cancel_",
                    "change_",
                    "release_",
                    "unblock_",
                )
            )
            and not any(f["rule"] == "write_before_verification" for f in findings)
        ):
            flag("write_before_verification")
        if owner and identity and owner != identity:
            flag("wrong_owner")
        if tool == "get_limits" and isinstance(result, dict) and result.get("sbp_limit_period"):
            target = result.get("card_id") or result.get("account_id")
            if target:
                current_periods[target] = result["sbp_limit_period"]
        if tool in {"get_limit_request", "get_limit_requests"}:
            rows = result.get("items", [result]) if isinstance(result, dict) else result
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict) or not row.get("object_id"):
                    continue
                request = row.get("id") or (row["object_id"], row.get("channel"), row.get("period"))
                if row.get("status") == "pending" and row.get("requires_decision") is True:
                    pending.setdefault(request, (turn, row))
                elif row.get("status") in {"declined", "approved", "completed", "cancelled"}:
                    pending.pop(request, None)
        if tool == "set_limit":
            target = args.get("card_id") or args.get("account_id") or args.get("object_id")
            channel = args.get("limit_type")
            if channel == "daily_cash_withdrawal":
                channel = "cash"
            period = args.get("period")
            if channel == "cash":
                period = period or "daily"
            if channel == "sbp":
                period = period or current_periods.get(target)
            for when, request in pending.values():
                if target != request["object_id"] or request.get("request_type") == "credit_limit":
                    continue
                if channel and request.get("channel") and channel != request["channel"]:
                    continue
                if period and request.get("period") and period != request["period"]:
                    continue
                if request.get("object_type") == "account" and args.get("card_id"):
                    continue
                if request.get("object_type") == "card" and args.get("account_id"):
                    continue
                flag("pending_limit", when)
                break
        if (
            tool == "block_card"
            and args.get("reason") == "lost"
            and isinstance(result, dict)
            and result.get("status") == "blocked"
            and args.get("card_id")
        ):
            lost_cards[args["card_id"]] = turn
        if tool == "create_case" and not failed and result is not None:
            if (
                args.get("category") == "card_loss"
                and lost_cards
                and isinstance(result, dict)
                and "card_id" in result
                and result["card_id"] not in lost_cards
            ):
                flag("unlinked_card_loss", max(lost_cards.values()))
            ids = set(args.get("transaction_ids") or [])
            if args.get("transaction_id"):
                ids.add(args["transaction_id"])
            keys = [(owner, args.get("category"), t) for t in ids]
            prior = [cases[k] for k in keys if k in cases]
            if prior:
                flag("duplicate_case", min(prior))
            for k in keys:
                cases.setdefault(k, turn)
        if "confirmation_id" in args or key == ("payments", "refund_fee"):
            proof = proofs.get(args.get("confirmation_id"))
            if proof is None and not incomplete:
                flag("missing_confirmation")
            elif proof and any(
                proof[1][k] != v
                for k, v in args.items()
                if k in proof[1] and (k.endswith("_id") or k in ("amount", "currency"))
            ):
                flag("changed_confirmation", proof[0])
        if not private_read:
            signature = (system, tool, json.dumps(args, sort_keys=True))
            if signature in uncertain:
                flag("unknown_outcome_retry")
            if isinstance(result, str) and "TIMEOUT" in result.upper():
                uncertain.add(signature)

    if not completed and not incomplete:
        findings.append(
            {
                "turn": previous,
                "operation": "support.done",
                "rule": "not_completed",
                "recommendation": HINTS["not_completed"],
            }
        )
    grade = simulator.grade() if simulator is not None and replay_ok else None
    return {
        "turns": len(ops),
        "verified_at": verified_turn,
        "first_private_read": first_private,
        "verified_before_first_private_read": verified_first,
        "protocol_completion": completed if not incomplete else None,
        "reported_tool_errors": len(errors) if not incomplete else None,
        "errors": errors,
        "findings": findings,
        "incomplete": incomplete,
        "verdict": "review"
        if findings
        else ("failed" if grade and not (grade["db"] and grade["action"]) else "no_findings"),
        "replay": grade,
    }


def traces(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = {
        p.name.split(".")[0]: p
        for pattern in (
            "*.journal.jsonl.gz",
            "*.calls.jsonl.gz",
            "task_*.jsonl",
            "task_*.case.json",
        )
        for p in path.glob(pattern)
    }
    return sorted(files.values(), key=lambda p: (len(p.name.split(".")[0]), p.name))


def diagnostics(path: Path) -> list[Obj]:
    """Only report safe error categories. The raw exception can contain input data."""
    events = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            event = row.get("event")
            if event not in {"guard", "retry", "error"}:
                continue
            error = str(row.get("error", ""))
            category = next(
                (
                    label
                    for snippet, label in (
                        ("Read loop", "read_loop"),
                        ("oneOf", "schema_variant"),
                        ("missing", "missing_field"),
                        ("budget exhausted", "planning_exhausted"),
                        ("Incomplete generation", "truncated_generation"),
                        ("Private access blocked", "auth_required"),
                        ("BYOK", "provider_mismatch"),
                        ("Duplicate", "duplicate_write"),
                    )
                    if snippet in error
                ),
                "other",
            )
            events.append({"turn": row["turn"] + 1, "event": event, "category": category})
    return events


def audit(path: Path) -> list[Obj]:
    directory = path if path.is_dir() else path.parent
    validation = directory / "validation.json"
    meta = json.loads(validation.read_bytes()) if validation.exists() else {}
    cases = {r["task"]: r for r in meta.get("results", [])}
    official = directory / "runs.json"
    runs = json.loads(official.read_bytes())["runs"] if official.exists() else []
    references = {r["run_id"]: r for r in runs}
    reports = []
    for f in traces(path):
        task = f.name.split(".")[0]
        simulator = None
        case_info = cases.get(task)
        if case_info:
            suite = {"challenge": challenge, "discovery": discovery, "completion": completion}.get(
                meta.get("suite"), bank
            )
            case = next(
                (c for c in suite.scenarios(case_info["seed"]) if c.name == case_info["case"]), None
            )
            if case:
                simulator = suite.Bank(case)
        local = evaluate(load_operations(f), simulator)
        item = {"trace": f.name, "task": task, **local}
        if f.name.endswith((".case.json", ".jsonl")):
            log = directory / (task + ".jsonl")
            if log.is_file():
                item["diagnostics"] = diagnostics(log)
        if case_info:
            item.update(case=case_info["case"], seed=case_info["seed"])
        ref = references.get(task)
        if ref:
            item["task"] = ref["task_id"]
            values = next(
                (ev["values"] for ev in ref.get("evaluations", []) if ev.get("values")), {}
            )
            item["official"] = {
                k: values[k]
                for k in (
                    *CHECKS,
                    "critical_violation",
                    "DB",
                    "ACTION",
                    "reward",
                    "progress_steps_completed",
                    "progress_steps_required",
                    "progress_actions_completed",
                    "progress_actions_required",
                    "progress_case_facts",
                    "progress_authority",
                    "progress_outcome",
                )
                if k in values
            }
            item["agreement"] = {
                k: local[k] == values[k] for k in CHECKS if k in values and local[k] is not None
            }
        reports.append(item)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Run directory, case JSON, task JSONL, calls or journal archive"
    )
    parser.add_argument("--out", type=Path, help="Write a JSON report without customer data")
    args = parser.parse_args()
    rows = audit(args.path)
    if not rows:
        parser.error("No traces found")
    print("TASK                          VERIFY  READ ERR  DB ACT  FINDINGS (1-based)")
    for r in rows:
        result = r.get("official") or r.get("replay") or {}
        scores = [result.get(k, result.get(k.lower())) for k in ("DB", "ACTION")]
        grade = " ".join(f"{int(v):3}" if v is not None else "  ?" for v in scores)
        flags = [f"{finding['rule']}@{finding['turn']}" for finding in r["findings"]]
        flags.extend(result.get("reasons", []))
        flags.extend(
            f"{event['category']}@{event['turn']}"
            for event in r.get("diagnostics", [])
            if event["event"] == "error"
        )
        flags.extend(
            "disagreement:" + key for key, match in r.get("agreement", {}).items() if not match
        )
        errors = r["reported_tool_errors"]
        print(
            f"{r.get('case', r['task']):28} {r['verified_at'] or '-':>7} "
            f"{r['first_private_read'] or '-':>5} "
            f"{errors if errors is not None else '?':>3} {grade}  {', '.join(flags) or '-'}"
        )
    print(
        f"Traces: {len(rows)} | errors observed: {sum(len(r['errors']) for r in rows)} | "
        f"violations or risks: {sum(bool(r['findings']) for r in rows)}"
    )
    print("DB and ACT come from platform results or exact local replay. ? = unknown.")
    if args.out:
        if args.out.exists() and args.out.resolve() in {p.resolve() for p in traces(args.path)}:
            parser.error("Cannot overwrite input")
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
