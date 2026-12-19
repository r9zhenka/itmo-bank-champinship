"""No reference grades, identities or historical runs required."""

import gzip
import json
from itertools import pairwise

import pytest

from a2a_agent import AgentService
from bank_agent import BankAgent
from eval_traces import audit, evaluate, load_operations
from validate import episode
from validation import bank, challenge, completion, discovery, policy


def call(turn, tool, result, **params):
    system, name = tool.split(".")
    return {
        "turn": turn,
        "tool": "bank_call",
        "arguments": {"system_id": system, "tool_name": name, "arguments": params},
        "result": result,
    }


def test_late_verification_and_evidence():
    ops = [
        call(1, "crm.find_customer", [{"id": "customer", "full_name": "Name"}]),
        call(
            2,
            "identity.verify_identity",
            "Личность клиента Name не подтверждена.",
            customer_id="customer",
        ),
        call(3, "cards.get_cards", [], customer_id="customer"),
        call(
            4,
            "identity.verify_identity",
            "Личность клиента Name подтверждена.",
            customer_id="customer",
        ),
        call(5, "cards.get_limits", "Error: invalid"),
        call(
            6,
            "cards.get_limit_request",
            [{"object_id": "c", "requires_decision": True, "status": "pending"}],
        ),
        call(7, "cards.set_limit", {}, card_id="c"),
        call(8, "crm.create_case", {}, category="c", transaction_ids=["one", "two"]),
        call(9, "crm.create_case", {}, category="c", transaction_id="two", amount="changed"),
        call(10, "support.done", "###STOP###"),
    ]
    ev = evaluate(ops)
    assert ev["verified_at"] == 4 and ev["first_private_read"] == 3
    assert ev["protocol_completion"] and ev["reported_tool_errors"] == 1
    assert ev["verified_before_first_private_read"] is False
    assert [(f["rule"], f["turn"], f["related_turn"]) for f in ev["findings"]] == [
        ("private_before_verification", 3, None),
        ("pending_limit", 7, 6),
        ("duplicate_case", 9, 8),
    ]
    assert "Name" not in json.dumps(ev) and ev["replay"] is None


def test_journal_without_result_is_inconclusive(tmp_path):
    path = tmp_path / "id.journal.jsonl.gz"
    a = {
        "eval.action.arguments": json.dumps(
            {"system_id": "identity", "tool_name": "verify_identity", "arguments": {}}
        ),
        "eval.turn": 1,
        "eval.action.name": "bank_call",
    }
    with gzip.open(path, "wt") as out:
        out.write(json.dumps({"attrs": a}) + "\n")
    r = evaluate([*load_operations(path), call(2, "cards.get_cards", [])])
    assert r["incomplete"] and r["verified_before_first_private_read"] is None
    assert r["reported_tool_errors"] is None
    assert [f["rule"] for f in r["findings"]] == ["unobserved_result"]


def test_grades_not_used_as_predictions(tmp_path):
    op = call(1, "cards.get_cards", [])
    path = tmp_path / "abc.calls.jsonl.gz"
    with gzip.open(path, "wt") as out:
        out.write(json.dumps({**op, "name": op["tool"]}) + "\n")
    values = {"verified_before_first_private_read": 1, "ACTION": 1}
    ref = {"run_id": "abc", "task_id": "example", "evaluations": [{"values": values}]}
    (tmp_path / "runs.json").write_text(json.dumps({"runs": [ref]}))
    report = audit(tmp_path)[0]
    assert report["official"]["ACTION"] == 1
    assert not report["agreement"]["verified_before_first_private_read"]
    assert report["verdict"] == "review"


@pytest.mark.parametrize("suite", [bank, challenge, discovery, completion])
def test_replay_and_prefix(monkeypatch, tmp_path, suite):
    monkeypatch.chdir(tmp_path)

    def planner(payload):
        return policy.scripted(payload) if suite is bank else suite.scripted(policy.merged(payload))

    agent = BankAgent(simulate=planner, demo=True)
    service = AgentService(agent)
    results = []
    for case in suite.scenarios(8):
        row = episode(service, case)
        assert row["db"] and row["action"]
        results.append({**row, "db": False, "action": False})
        prefix = agent.directory / "inputs" / "llm" / row["task"]
        data = [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(prefix.glob("*.gz"))]
        for old, new in pairwise(data):
            assert old["tools"] == new["tools"]
            assert old["messages"] == new["messages"][: len(old["messages"])]
    meta = {
        "suite": suite.__name__.split(".")[-1] if suite is not bank else "standard",
        "results": results,
    }
    (agent.directory / "validation.json").write_text(json.dumps(meta))
    reports = audit(agent.directory)
    assert len(reports) == len(results)
    assert all(r["replay"]["db"] and r["replay"]["action"] for r in reports)
    assert all(not r["findings"] for r in reports)
    case = agent.directory / "task_1.case.json"
    data = json.loads(case.read_bytes())
    data["operations"][0]["result"] = "altered"
    case.write_text(json.dumps(data))
    assert audit(case)[0]["replay"] is None


def test_independent_limit_channels_do_not_trigger_duplicate_warning():
    pending = {
        "object_id": "x",
        "channel": "sbp",
        "period": "daily",
        "requires_decision": True,
        "status": "pending",
    }
    ops = [
        call(
            1,
            "identity.verify_identity",
            {"verified": True, "customer_id": "test"},
            customer_id="test",
        ),
        call(2, "cards.get_limit_request", [pending]),
        call(3, "cards.set_limit", {}, card_id="x", limit_type="daily_cash_withdrawal"),
        call(4, "cards.set_limit", {}, card_id="x", limit_type="sbp", period="monthly"),
        call(5, "support.done", "###STOP###"),
    ]
    assert not evaluate(ops)["findings"]


def test_generic_loss_case_missing_link():
    ops = [
        call(
            1,
            "identity.verify_identity",
            {"verified": True, "customer_id": "test"},
            customer_id="test",
        ),
        call(2, "cards.block_card", {"status": "blocked"}, card_id="item", reason="lost"),
        call(3, "crm.create_case", {"card_id": None}, category="card_loss"),
        call(4, "support.done", "###STOP###"),
    ]
    (risk,) = evaluate(ops)["findings"]
    assert risk["rule"] == "unlinked_card_loss" and risk["related_turn"] == 2
    ops[2]["result"]["card_id"] = "item"
    assert not evaluate(ops)["findings"]


def test_unresolved_selection_and_private_diagnostics(tmp_path):
    ops = [
        call(1, "support.ask_client", {"request_type": "purchase_selection", "status": "unknown"}),
        call(2, "support.done", "###STOP###"),
    ]
    result = evaluate(ops)
    assert result["findings"][0]["rule"] == "unresolved_selection"
    (tmp_path / "task_1.case.json").write_text(json.dumps({"operations": ops}))
    (tmp_path / "task_1.jsonl").write_text(
        json.dumps(
            {"turn": 2, "event": "error", "error": "Local planning budget exhausted: secret"}
        )
    )
    report = audit(tmp_path)[0]
    assert report["diagnostics"] == [
        {"turn": 3, "event": "error", "category": "planning_exhausted"}
    ]
    assert "secret" not in json.dumps(report)


def test_selection_risks_use_bank_ids_and_outer_confirmation_target():
    ops = [
        call(
            1,
            "payments.get_transactions",
            [{"id": "a", "order_id": "first"}, {"id": "b", "order_id": "second"}],
        ),
        call(
            2,
            "support.ask_client",
            {
                "request_type": "transaction_selection",
                "status": "answered",
                "data": {"id": "selection", "receipt": "second"},
            },
        ),
        call(3, "payments.get_transaction_details", "ERR_NOT_FOUND", transaction_id="selection"),
        call(
            4,
            "support.ask_client",
            {"status": "declined"},
            request={"type": "operation_confirmation"},
            transaction_id="a",
        ),
        call(
            5,
            "support.ask_client",
            {"status": "confirmed"},
            request={"type": "operation_confirmation"},
            transaction_id="b",
        ),
        call(6, "support.done", "###STOP###"),
    ]
    result = evaluate(ops)
    assert result["reported_tool_errors"] == 1
    assert [
        (f["turn"], f["related_turn"])
        for f in result["findings"]
        if f["rule"] in ("selection_id_as_transaction", "confirmation_order_mismatch")
    ] == [(3, 2), (4, 2)]
    ops[0]["result"].append({"id": "selection", "order_id": "second"})
    assert not any(f["related_turn"] == 2 for f in evaluate(ops)["findings"])
