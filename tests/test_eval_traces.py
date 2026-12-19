"""No reference grades, identities or historical runs required."""

import gzip
import json
from itertools import pairwise

import pytest

from a2a_agent import AgentService
from bank_agent import BankAgent
from eval_traces import audit, evaluate, load_operations
from validate import episode
from validation import bank, challenge, policy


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


@pytest.mark.parametrize("suite", [bank, challenge])
def test_replay_and_prefix(monkeypatch, tmp_path, suite):
    monkeypatch.chdir(tmp_path)

    def planner(payload):
        return (
            policy.scripted(payload)
            if suite is bank
            else challenge.scripted(policy.merged(payload))
        )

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
    meta = {"suite": "challenge" if suite is challenge else "standard", "results": results}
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
