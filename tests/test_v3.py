"""V3 contract tests with synthetic data and no live model or Train access."""

import json
from copy import deepcopy

import pytest
from test_controller import authenticate, execute, propose

from a2a_agent import Incoming, RunSetup, TaskState
from agent_v2.catalog import Catalog
from agent_v3.controller import (
    EVIDENCE_REVIEW,
    FINAL_REVIEW,
    NO_CONSENT,
    SELECTION_REVIEW,
    SENT_NOTICE,
    Controller,
)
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


@pytest.mark.parametrize("pair", [("v3.11", "v3.12"), ("v3.9", "v3.13")])
def test_reasoning_ablation_preserves_the_entire_visible_conversation(pair):
    outputs = []
    for variant in pair:
        bank, controller = episode(variant=variant)
        initial = controller.payload({"reasoning": {"effort": "high"}}, "system", 0)
        authenticate(bank, controller)
        controller.payload({}, "system", bank.turns)
        call = operation("cards", "get_cards")
        call["reasoning_details"] = [{"type": "reasoning.encrypted", "data": "opaque"}]
        result = submit(bank, controller, call)
        assert initial["messages"] == result["messages"][: len(initial["messages"])]
        assert call["reasoning_details"][0]["data"] == "opaque"
        assert result["messages"][-2]["tool_calls"] == call["tool_calls"]
        assert "get_cards" in result["messages"][-1]["content"]
        outputs.append(deepcopy(result))
    assert outputs[0]["messages"][-2].pop("reasoning_details") == call["reasoning_details"]
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("variant", ["v3.9", "v3.10", "v3.11", "v3.12", "v3.13"])
def test_scope_guidance_never_substitutes_for_identity(variant):
    bank, controller = episode(mode="refused", variant=variant)
    authenticate(bank, controller)
    with pytest.raises(ValueError, match="Private access"):
        controller.propose(operation("cards", "get_cards"), bank.turns)
    assert not bank.verified and not bank.writes


@pytest.mark.parametrize("variant_to_test", ["v3.14", "v3.14b"])
def test_final_review_preserves_v312_payloads_through_a_bank_write(variant_to_test):
    traces = []
    for variant in ("v3.12", variant_to_test):
        bank, controller = episode(variant=variant)
        initial = controller.payload({}, "system", 0)
        authenticate(bank, controller)
        read = operation("cards", "get_cards")
        read["reasoning_details"] = [{"type": "reasoning.encrypted", "data": "opaque"}]
        submit(bank, controller, read)
        block = operation("cards", "block_card", card_id="$CARD_1", reason="lost")
        result = submit(bank, controller, block)
        assert bank.writes == 1
        traces.append((initial, result))
    assert traces[0] == traces[1]


@pytest.fixture(params=["v3.14", "v3.14b", "v3.16", "v3.18"])
def review_episode(request):
    bank, controller = episode(variant=request.param)
    assert controller.hide_draft == (request.param != "v3.14")
    bank.tools["support", "send_support_message"] = {
        "system_id": "support",
        "tool_name": "send_support_message",
        "description": "Reply to the authenticated customer",
        "input_schema": schema({"customer_id": STRING, "text": STRING}),
    }
    authenticate(bank, controller)
    controller.payload({}, "system", bank.turns)
    return bank, controller


def open_support_schema(bank, controller, tool):
    lookup = propose("bank_directory", operation="open_tool", system_id="support", tool_name=tool)
    submit(bank, controller, lookup)


@pytest.mark.parametrize("first", ["send_support_message", "done"])
@pytest.mark.parametrize("deferred", [False, True])
def test_final_review_is_shared_and_allows_immediate_retry_or_more_work(
    review_episode, first, deferred
):
    bank, controller = review_episode
    reply = operation("support", "send_support_message", text="Checked")
    done = operation("support", "done")
    message = reply if first == "send_support_message" else done
    if not deferred:
        open_support_schema(bank, controller, first)
    prefix = deepcopy(controller.messages)
    turn = controller.propose(message, bank.turns)
    if deferred:
        assert turn.calls[0]["name"] == "bank_directory"
        execute(bank, controller, turn)
        turn = controller.automatic(bank.turns)
    assert turn is None and controller.completion_review
    assert controller.automatic(bank.turns) is None and not bank.done
    snapshot = controller.payload({}, "system", bank.turns)["messages"]
    assert snapshot[: len(prefix)] == prefix
    state = json.loads(snapshot[-1]["content"])
    assert state["last_notice"]
    if first == "send_support_message":
        assert ("Checked" in json.dumps(snapshot)) == (not controller.hide_draft)
    if deferred:
        assert state["history"]["records"][-1]["tool"] == "open_tool"
        submit(bank, controller, operation("cards", "get_cards"))
    if first == "send_support_message":
        (call,) = controller.propose(reply, bank.turns).calls
        assert call["name"] == "bank_call"
        assert call["arguments"]["tool_name"] == first
        assert call["arguments"]["arguments"] == {"text": "Checked", "customer_id": bank.customer}
        bank.turns += 1
        controller.receive(Incoming(None, {call["id"]: '{"status":"sent"}'}, None, None))
        delivered = controller.payload({}, "system", bank.turns)["messages"]
        assert delivered[: len(snapshot)] == snapshot
        state = json.loads(delivered[-1]["content"])
        assert state["last_notice"] == (SENT_NOTICE if controller.explain_sent else "")
        assert state["history"]["records"][-1]["result"] == {"status": "sent"}
        assert not controller.entities.confirmations
        assert controller.automatic(bank.turns) is None
    submit(bank, controller, done)
    assert bank.done


@pytest.mark.parametrize("deferred", [False, True])
def test_invalid_reply_does_not_consume_review(review_episode, deferred):
    bank, controller = review_episode
    invalid = operation("support", "send_support_message", text=123)
    if deferred:
        lookup = controller.propose(invalid, bank.turns)
        execute(bank, controller, lookup)
        with pytest.raises(ValueError):
            controller.automatic(bank.turns)
    else:
        open_support_schema(bank, controller, "send_support_message")
        with pytest.raises(ValueError):
            controller.propose(invalid, bank.turns)
    assert not controller.completion_review
    valid = operation("support", "send_support_message", text="Checked")
    assert controller.propose(valid, bank.turns) is None and controller.completion_review


@pytest.mark.parametrize("tool", ["send_support_message", "done"])
def test_final_attempt_with_open_schema_skips_only_review(review_episode, tool):
    bank, controller = review_episode
    open_support_schema(bank, controller, tool)
    with pytest.raises(ValueError):
        controller.propose(operation("support", tool, extra="x"), bank.turns, final_attempt=True)
    args = {"text": "Checked"} if tool == "send_support_message" else {}
    turn = controller.propose(operation("support", tool, **args), bank.turns, final_attempt=True)
    assert not controller.completion_review
    (call,) = turn.calls
    assert call["name"] == "bank_call" and call["arguments"]["tool_name"] == tool


def test_public_done_without_identity_needs_no_review():
    bank, controller = episode("rates", variant="v3.14")
    submit(bank, controller, operation("support", "done"))
    assert bank.done and not controller.completion_review


@pytest.mark.parametrize(
    ("variant", "deferred"), [("v3.15b", False), ("v3.16", False), ("v3.16", True)]
)
def test_confirmation_review_precedes_dispatch_and_preserves_final_review(variant, deferred):
    bank, ctrl = episode("multiple", variant=variant)
    authenticate(bank, ctrl)
    question = operation("support", "ask_client", request={"type": "card_last4"})
    submit(bank, ctrl, question)
    assert "selected" in bank.events and not ctrl.completion_review
    properties = bank.tools["support", "ask_client"]["input_schema"]["properties"]
    properties["transaction_id"] = STRING
    properties["request"]["oneOf"].append(
        schema({"type": {"const": "operation_confirmation"}, "amount": {"type": "number"}})
    )
    # Identity already opened ask_client. Exercise cold and warm payment schemas.
    ctrl.catalog = Catalog()
    if not deferred:
        open_support_schema(bank, ctrl, "ask_client")
    request = {"type": "operation_confirmation", "amount": 81327}
    alias = ctrl.entities.bind("transaction", "test-payment")
    confirm = operation("support", "ask_client", transaction_id=alias, request=request)
    prefix = deepcopy(ctrl.messages)
    turn = ctrl.propose(confirm, bank.turns)
    if deferred:
        assert turn.calls[0]["name"] == "bank_directory"
        execute(bank, ctrl, turn)
        turn = ctrl.automatic(bank.turns)
    if variant == "v3.16":
        assert turn is None and ctrl.completion_review and not ctrl.pending
        assert ctrl.automatic(bank.turns) is None
        snapshot = ctrl.payload({}, "system", bank.turns)["messages"]
        assert snapshot[: len(prefix)] == prefix
        assert json.loads(snapshot[-1]["content"])["last_notice"] == SELECTION_REVIEW
        assert "81327" not in json.dumps(snapshot) and alias not in json.dumps(snapshot)
        turn = ctrl.propose(confirm, bank.turns)
    (call,) = turn.calls
    assert not ctrl.completion_review
    assert call["name"] == "bank_call" and call["arguments"]["tool_name"] == "ask_client"
    assert call["arguments"]["arguments"] == {
        "customer_id": bank.customer,
        "transaction_id": "test-payment",
        "request": request,
    }
    bank.turns += 1
    ctrl.receive(Incoming(None, {call["id"]: '{"status":"declined"}'}, None, None))
    ctrl.payload({}, "system", bank.turns)
    open_support_schema(bank, ctrl, "done")
    done = operation("support", "done")
    assert ctrl.propose(done, bank.turns) is None and ctrl.completion_review
    notice = ctrl.payload({}, "system", bank.turns)["messages"][-1]
    expected = EVIDENCE_REVIEW if variant == "v3.16" else FINAL_REVIEW
    assert json.loads(notice["content"])["last_notice"] == expected
    submit(bank, ctrl, done)
    assert bank.done


def test_pending_number_rendered_only_in_sent_message(review_episode):
    bank, ctrl = review_episode
    open_support_schema(bank, ctrl, "send_support_message")
    row = {
        "customer_id": bank.customer,
        "id": "application-109",
        "object_id": "local-card",
        "status": "pending",
        "requires_decision": True,
    }
    alias = ctrl.entities.observe("get_limit_request", [row])[0]["id"]
    reply = operation("support", "send_support_message", text=f"Pending {alias}.")
    assert ctrl.propose(reply, bank.turns) is None
    ctrl.payload({}, "system", bank.turns)
    (call,) = ctrl.propose(reply, bank.turns).calls
    expected = row["id"] if ctrl.evidence_review else alias
    assert call["arguments"]["arguments"]["text"] == f"Pending {expected}."
    assert row["id"] not in json.dumps(ctrl.previous)
    assert alias in json.dumps(ctrl.previous)


def test_unknown_request_or_owner_cannot_supply_a_number():
    _, ctrl = episode(variant="v3.16")
    ids = ctrl.entities
    ids.customer = "owner"
    row = {"id": "req", "object_id": "obj", "status": "pending", "requires_decision": True}
    alias = ids.observe("get_limit_request", [row])[0]["id"]
    for text in (alias, "$REQUEST_42"):
        with pytest.raises(ValueError, match="verified pending"):
            ids.render_pending_requests(text)
    ids.observe("get_limit_request", [{**row, "customer_id": "owner"}])
    assert ids.render_pending_requests(alias + " $CARD_1") == "req $CARD_1"
    ids.customer = "other"
    with pytest.raises(ValueError, match="verified pending"):
        ids.render_pending_requests(alias)


def record_reply(controller, system, name, result, index, *, args=None, user_text=None):
    controller.dispatch(
        "bank_call", {"system_id": system, "tool_name": name, "arguments": args or {}}, index
    )
    response = {controller.pending["id"]: json.dumps(result)}
    controller.receive(Incoming(None, response, user_text, None))
    payload = controller.payload({}, "system", index + 1)
    return json.loads(payload["messages"][-1]["content"])


@pytest.mark.parametrize(
    ("bank_date", "past"),
    [(None, None), ("2025-04-09", False), ("2025-04-10", False), ("2025-04-11", True)],
)
def test_hold_comparison_is_evidence_only(bank_date, past):
    bank, ctrl = episode(variant="v3.15b")
    authenticate(bank, ctrl)
    ctrl.payload({}, "system", bank.turns)
    hold = dict(
        id="reserved",
        customer_id=bank.customer,
        status="hold",
        kind="purchase",
        card_id="private-card",
        merchant="cafe 123",
        order_id="one",
        amount="120.00",
        currency="EUR",
        hold_expires_at="2025-04-10",
        release_allowed="False",
    )
    posted = {**hold, "id": "cleared", "status": "posted", "amount": 120, "hold_expires_at": None}
    items = [posted, {**posted, "id": "other", "order_id": "two"}, hold]
    first = record_reply(ctrl, "payments", "get_transactions", {"items": items}, 10)
    assert first["hold_review"]["observed"][0]["past_expiry"] is None
    state = record_reply(ctrl, "core_banking", "get_bank_date", {"date": bank_date}, 11)
    (item,) = state["hold_review"]["observed"]
    assert item["past_expiry"] is past
    assert item["release_allowed"] == "False"
    assert item["candidate_count"] == 1
    assert item["posted_candidates"][0]["id"] == "$TRANSACTION_1"
    assert "private-card" not in json.dumps(ctrl.messages)
    assert ctrl.automatic(12) is None and not ctrl.pending
    newer = record_reply(
        ctrl, "payments", "get_transaction_details", {**hold, "release_allowed": False}, 12
    )
    assert newer["hold_review"]["observed"][0]["release_allowed"] is False
    record_reply(ctrl, "payments", "release_hold", {**hold, "status": "declined"}, 13)
    final = record_reply(ctrl, "payments", "get_transaction_details", posted, 14)
    assert "hold_review" not in final


def test_no_hold_context_for_other_payments():
    messages = []
    for variant in ("v3.14b", "v3.15b"):
        bank, ctrl = episode(variant=variant)
        authenticate(bank, ctrl)
        ctrl.payload({}, "system", bank.turns)
        record_reply(ctrl, "core_banking", "get_bank_date", {"date": "2025-04-11"}, 10)
        rows = [
            {"id": "pending", "status": "blocked", "kind": "transfer", "release_allowed": True},
            {"id": "approved", "status": "posted", "kind": "purchase"},
            {"id": "foreign", "status": "hold", "kind": "purchase", "customer_id": "somebody-else"},
        ]
        record_reply(ctrl, "payments", "get_transactions", {"items": rows}, 11)
        messages.append(ctrl.messages)
    assert messages[0] == messages[1]


def test_purchase_release_checks_the_selected_hold_against_bank_date():
    bank, ctrl = episode(variant="v3.15b")
    authenticate(bank, ctrl)
    ctrl.payload({}, "system", bank.turns)
    bank.tools["payments", "release_hold"] = {
        "system_id": "payments",
        "tool_name": "release_hold",
        "description": "Release a purchase authorization",
        "input_schema": schema({"transaction_id": STRING}),
    }
    submit(
        bank,
        ctrl,
        propose(
            "bank_directory", operation="open_tool", system_id="payments", tool_name="release_hold"
        ),
    )

    def release(index):
        return ctrl.propose(
            operation("payments", "release_hold", transaction_id=f"$TRANSACTION_{index}"), 20
        )

    items = [
        dict(id="new", status="hold", kind="purchase", hold_expires_at="2027-04-11"),
        dict(id="old", status="hold", kind="purchase", hold_expires_at="2027-04-09"),
        dict(id="paid", status="posted", kind="purchase"),
        dict(id="undated", status="hold", kind="purchase"),
    ]
    record_reply(ctrl, "payments", "get_transactions", {"items": items}, 10)
    with pytest.raises(ValueError, match="get_bank_date"):
        release(2)
    record_reply(ctrl, "core_banking", "get_bank_date", {"date": "2027-04-10"}, 11)
    with pytest.raises(ValueError, match="not expired"):
        release(1)
    with pytest.raises(ValueError, match="on hold"):
        release(3)
    with pytest.raises(ValueError, match="hold_expires_at"):
        release(4)
    assert ctrl.pending is None
    (call,) = release(2).calls
    assert call["arguments"]["arguments"] == {"transaction_id": "old"}
    outcome = dict(items[1], status="declined", hold_expires_at=None)
    ctrl.receive(Incoming(None, {call["id"]: json.dumps(outcome)}, None, None))
    state = json.loads(ctrl.payload({}, "system", 21)["messages"][-1]["content"])
    assert (
        state["last_notice"] and state["history"]["records"][-1]["result"]["status"] == "declined"
    )
    with pytest.raises(ValueError, match="on hold"):
        release(2)


@pytest.mark.parametrize(
    ("variant", "result", "user_text", "ask_available"),
    [
        ("v3.17", {"status": "sent"}, None, True),
        ("v3.18", {"status": "queued"}, None, True),
        ("v3.18", {"status": "sent", "error": "failed"}, None, True),
        ("v3.18", {"status": "sent"}, "No thanks", True),
        ("v3.18", {"status": "sent"}, None, False),
    ],
)
def test_sent_notice_requires_success_and_available_channel(
    variant, result, user_text, ask_available
):
    bank, ctrl = episode(variant=variant)
    authenticate(bank, ctrl)
    if not ask_available:
        ctrl.catalog = Catalog()
    state = record_reply(
        ctrl, "support", "send_support_message", result, bank.turns, user_text=user_text
    )
    assert not state["last_notice"]


def test_mixed_channels_do_not_assume_an_outgoing_message_cannot_get_a_reply():
    bank, _ = episode()
    setup = bank.setup
    rules = {**setup["rules"], "channels": ["tools", "user_messages"]}
    ctrl = Controller(
        RunSetup(setup["instructions"], setup["tools"], rules, bank.opening), variant="v3.18"
    )
    authenticate(bank, ctrl)
    state = record_reply(ctrl, "support", "send_support_message", {"status": "sent"}, bank.turns)
    assert not state["last_notice"]


@pytest.mark.parametrize(
    ("kind", "status", "expected"),
    [
        ("appointment_confirmation", "declined", NO_CONSENT),
        ("appointment_confirmation", "unknown", NO_CONSENT),
        ("appointment_confirmation", "confirmed", ""),
        ("appointment_time", "unknown", ""),
    ],
)
def test_consent_hint_depends_on_request_and_reply(kind, status, expected):
    bank, ctrl = episode(variant="v3.18")
    authenticate(bank, ctrl)
    state = record_reply(
        ctrl,
        "support",
        "ask_client",
        {"status": status, "request_type": kind},
        bank.turns,
        args={"request": {"type": kind}},
    )
    assert state["last_notice"] == expected
    assert not ctrl.entities.confirmations
    assert ctrl.automatic(bank.turns + 1) is None
