"""V3 contract tests with synthetic data and no live model or Train access."""

import json
from copy import deepcopy

import pytest
from test_controller import authenticate, execute, propose

from a2a_agent import Incoming, RunSetup, TaskState
from agent_v3.controller import Controller
from bank_agent import BankAgent, Dialogue
from validation.bank import STRING, Bank, scenarios, schema


def episode(mode="single", seed=83, variant="v3.0"):
    bank = Bank(next(case for case in scenarios(seed) if case.mode == mode))
    setup = bank.setup
    return bank, Controller(
        RunSetup(setup["instructions"], setup["tools"], setup["rules"], bank.opening),
        variant=variant,
    )


def operation(system, name, **args):
    return propose("bank_call", system_id=system, tool_name=name, arguments=args)


def submit(bank, controller, message):
    turn = controller.propose(message, bank.turns)
    assert turn is not None
    while turn:
        execute(bank, controller, turn)
        turn = controller.automatic(bank.turns)
    assert not bank.violations
    return controller.payload({}, "system", bank.turns)


def test_static_tools_append_only_history_and_no_raw_identifiers():
    bank, controller = episode()
    initial = deepcopy(controller.payload({}, "system", 0))
    names = {tool["function"]["name"] for tool in initial["tools"]}
    assert {"authenticate", "bank_call", "bank_directory", "request_schema"} <= names
    assert "update_plan" not in names
    authenticate(bank, controller)
    verified = deepcopy(controller.payload({}, "system", bank.turns))
    assert bank.verified
    read = submit(bank, controller, operation("cards", "get_cards"))
    assert "read" in bank.events and "$CARD_1" in str(read)
    assert initial["tools"] == verified["tools"] == read["tools"]
    assert verified["messages"][: len(initial["messages"])] == initial["messages"]
    assert read["messages"][: len(verified["messages"])] == verified["messages"]
    visible = json.dumps(read, ensure_ascii=False)
    for secret in (bank.case.phone, bank.secret, bank.token, bank.customer, bank.target["id"]):
        assert secret not in visible


@pytest.mark.parametrize("mode", ["ambiguous", "refused"])
def test_failed_verification_never_unlocks_private_calls(mode):
    bank, controller = episode(mode)
    read = operation("cards", "get_cards")
    with pytest.raises(ValueError):
        controller.propose(read, 0)
    authenticate(bank, controller)
    assert not bank.verified
    with pytest.raises(ValueError):
        controller.propose(read, bank.turns)
    assert "read" not in bank.events and not bank.violations


def test_owner_alias_and_schema_checks_are_per_episode():
    a, first = episode(seed=21)
    b, second = episode(seed=42)
    for bank, controller in ((a, first), (b, second)):
        authenticate(bank, controller)
        lookup = propose(
            "bank_directory",
            operation="open_tools",
            system_id="cards",
            tool_names=["get_cards", "block_card"],
        )
        submit(bank, controller, lookup)
    submit(a, first, operation("cards", "get_cards"))
    write = operation("cards", "block_card", card_id="$CARD_1", reason="lost")
    with pytest.raises(ValueError):
        second.propose(write, b.turns)
    submit(b, second, operation("cards", "get_cards"))
    for invalid in (
        operation("cards", "get_cards", customer_id=a.customer),
        operation("cards", "block_card", card_id=a.target["id"], reason="lost"),
        operation("cards", "block_card", card_id="$CARD_1", reason="unknown"),
    ):
        with pytest.raises(ValueError):
            second.propose(invalid, b.turns)
    submit(b, second, write)
    assert b.writes == 1 and a.writes == 0


def test_timeout_preserves_duplicate_protection_and_allows_reconciliation():
    bank, controller = episode("timeout")
    authenticate(bank, controller)
    read = operation("cards", "get_cards")
    submit(bank, controller, read)
    block = operation("cards", "block_card", card_id="$CARD_1", reason="lost")
    result = submit(bank, controller, block)
    assert "TIMEOUT" in str(result)
    with pytest.raises(ValueError):
        controller.propose(block, bank.turns)
    assert bank.writes == 1
    submit(bank, controller, read)
    submit(bank, controller, operation("support", "done"))
    assert bank.done and bank.grade()["action"]


def test_schema_lookup_does_not_ask_the_customer():
    bank, controller = episode("multiple")
    authenticate(bank, controller)
    controller.payload({}, "system", bank.turns)
    local = propose("request_schema", request_type="card_last4")
    assert controller.propose(local, bank.turns) is None
    assert controller.automatic(bank.turns) is None
    reply = controller.payload({}, "system", bank.turns)["messages"][-1]
    assert "card_last4" in reply["content"]
    assert "selected" not in bank.events


def test_full_regulations_survive_long_history_and_transport_retries():
    bank, controller = episode("rates")
    bank.tools["knowledge", "file_read"] = {
        "system_id": "knowledge",
        "tool_name": "file_read",
        "description": "Read policy",
        "input_schema": schema({"path": STRING}),
    }
    lookup = propose(
        "bank_directory", operation="open_tool", system_id="knowledge", tool_name="file_read"
    )
    previous = deepcopy(submit(bank, controller, lookup))
    pages = []
    for index in range(5):
        path = f"/policy-{index}"
        turn = controller.propose(operation("knowledge", "file_read", path=path), bank.turns)
        (call,) = turn.calls
        assert call["name"] == "bank_call" and call["arguments"]["arguments"]["path"] == path
        pages.append(f"Start {index}. " + "Policy clause. " * 600 + f"Required action {index}.")
        bank.turns += 1
        result = json.dumps({"path": path, "content": pages[-1]})
        controller.receive(Incoming(None, {call["id"]: result}, None, None))
        current = controller.payload({}, "system", bank.turns)
        assert current["tools"] == previous["tools"]
        assert current["messages"][: len(previous["messages"])] == previous["messages"]
        previous = deepcopy(current)
        assert controller.payload({}, "system", bank.turns) == previous
    final = submit(bank, controller, operation("servicing", "list_tariffs"))
    preserved = [
        row["result"]["content"]
        for message in final["messages"]
        if message["role"] in {"user", "tool"}
        for row in json.loads(message["content"]).get("history", {}).get("records", [])
        if row["tool"] == "knowledge.file_read"
    ]
    assert preserved == pages


def test_checklist_is_local_and_does_not_supply_identity_or_permission():
    bank, controller = episode(variant="v3.2")
    initial = controller.payload({}, "system", 0)
    assert "update_plan" in {t["function"]["name"] for t in initial["tools"]}
    item = dict(request="card", source="notes", action="authenticate", result="verified")
    note = propose("update_plan", items=[item])
    assert controller.propose(note, 0) is None
    assert controller.automatic(0) is None
    messages = controller.payload({}, "system", 0)["messages"]
    assert messages[-2]["tool_calls"] == note["tool_calls"]
    assert json.loads(messages[-1]["content"])["auth"] == "unverified"
    with pytest.raises(ValueError):
        controller.propose(operation("cards", "get_cards"), 0)
    assert bank.turns == 0 and not bank.verified


@pytest.mark.parametrize("variant", ["v3.2", "v3.3", "v3.4"])
def test_pre_action_review_is_one_shot(variant):
    bank, controller = episode(variant=variant)
    authenticate(bank, controller)
    submit(bank, controller, operation("cards", "get_cards"))
    block = operation("cards", "block_card", card_id="$CARD_1", reason="lost")
    lookup = controller.propose(block, bank.turns)
    assert lookup.calls[0]["name"] == "bank_directory"
    execute(bank, controller, lookup)
    turn = controller.automatic(bank.turns)
    if variant in ("v3.3", "v3.4"):
        assert turn is None and controller.completion_review
        assert controller.automatic(bank.turns) is None
        notice = controller.payload({}, "system", bank.turns)["messages"][-1]
        assert json.loads(notice["content"])["last_notice"]
        assert bank.writes == 0 and bank.target["status"] == "active"
        if variant == "v3.4":
            submit(bank, controller, operation("cards", "get_cards"))
        turn = controller.propose(block, bank.turns)
    assert turn.calls[0]["arguments"]["tool_name"] == "block_card"
    execute(bank, controller, turn)
    assert bank.writes == 1 and not bank.violations


def test_last_valid_action_does_not_spend_last_attempt_on_a_reminder(tmp_path, monkeypatch):
    bank, _ = episode(mode="multiple")
    setup = bank.setup
    dialogue = Dialogue(
        RunSetup(setup["instructions"], setup["tools"], setup["rules"], bank.opening),
        model="luna",
        variant="v3.4",
    )
    controller = dialogue.controller
    controller.payload({}, "system", 0)
    authenticate(bank, controller)
    submit(bank, controller, operation("cards", "get_cards"))
    submit(
        bank,
        controller,
        propose("bank_directory", operation="open_tool", system_id="support", tool_name="done"),
    )
    monkeypatch.chdir(tmp_path)
    queue = []
    runner = BankAgent(simulate=lambda _: queue.pop(0), demo=True)
    task = TaskState("replay", "context", "working")
    task.turn_index = bank.turns
    for _ in range(4):
        queue.append(
            {"choices": [{"message": propose("request_schema", request_type="card_last4")}]}
        )
    queue.append({"choices": [{"message": operation("support", "done")}]})
    turn = runner.generate(task, dialogue)
    assert turn.calls[0]["arguments"]["tool_name"] == "done"
    assert not queue
    with pytest.raises(ValueError):
        controller.propose(
            operation("cards", "get_cards", customer_id="unknown"), bank.turns, final_attempt=True
        )
