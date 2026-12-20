"""Payment selection through the public controller using synthetic results."""

import json

import pytest
from test_controller import authenticate, propose, real_bank

from a2a_agent import Incoming
from agent_v2.payments import ACCOUNT_QUESTION, PaymentEvidence


def controller_with_payments():
    bank, controller = real_bank()
    authenticate(bank, controller)
    for system, name in [
        ("payments", "get_transactions"),
        ("support", "ask_client"),
        ("crm", "create_case"),
    ]:
        schema = {"type": "object"}
        if name == "ask_client":
            requests = [
                {"properties": {"type": {"const": tag}}}
                for tag in (ACCOUNT_QUESTION, "transaction_selection")
            ]
            schema["properties"] = {"request": {"oneOf": requests}}
        controller.catalog.observe(
            {"operation": "open_tool"},
            {"system_id": system, "tool_name": name, "input_schema": schema},
        )
    return controller


def respond(controller, message, result, index):
    turn = controller.propose(message, index)
    controller.receive(Incoming(None, {turn.calls[0]["id"]: json.dumps(result)}, None, None))
    return json.loads(controller.payload({}, "sys", index + 1)["messages"][-1]["content"])


def accounts(status="answered"):
    return {
        "request_type": ACCOUNT_QUESTION,
        "status": status,
        "data": {"wrong_account": "007", "correct_account": "008"},
    }


def test_question_then_verified_execution_and_conditional_balance():
    controller = controller_with_payments()
    base = {"execution_account": "007", "amount": "17.05", "status": "posted"}
    link = {"original_transaction_id": "bill", "amount": "1.25", "status": "posted"}
    rows = [
        {**link, "id": "credit"},
        {**base, "id": "bill", "template_history": [{"account": "008"}]},
        {
            **base,
            "id": "other",
            "execution_account": "008",
            "template_history": [{"account": "007"}],
        },
        {**link, "id": "pending", "status": "processing"},
        {**link, "id": "unrelated", "original_transaction_id": "other"},
        {**base, "id": "foreign", "customer_id": "unrelated-client"},
        {**link, "id": "credit"},
    ]
    state = respond(controller, propose("payments__get_transactions"), {"items": rows}, 8)
    assert state["payment_evidence"]["request"] == {"type": ACCOUNT_QUESTION}
    assert controller.pending is None
    question = propose("support__ask_client", request=state["payment_evidence"]["request"])
    state = respond(controller, question, accounts(), 9)
    evidence = state["payment_evidence"]
    assert evidence["match_count"] == 1
    assert "007" not in str(evidence)
    (candidate,) = evidence["wrong_account_matches"]
    assert candidate["remaining_if_posted_links_are_refunds"] == "15.80"
    assert len(candidate["linked"]) == 2
    alias = candidate["transaction_id"]
    assert controller.entities.resolve({"transaction_id": alias}) == {"transaction_id": "bill"}
    assert not controller.entities.confirmations
    args = {
        "transaction_ids": [alias],
        "utility_wrong_account": "007",
        "utility_correct_account": "008",
        "amount": 17.05,
    }
    assert controller.propose(propose("crm__create_case", **args), 10) is None
    assert controller.pending is None
    assert "payment_evidence" in json.loads(
        controller.payload({}, "sys", 10)["messages"][-1]["content"]
    )
    with pytest.raises(ValueError, match="Supplier accounts"):
        controller.propose(
            propose("crm__create_case", **{**args, "utility_wrong_account": "008"}), 10
        )
    turn = controller.propose(propose("crm__create_case", **{**args, "amount": 15.80}), 10)
    sent = turn.calls[0]["arguments"]["arguments"]
    assert sent["transaction_ids"] == ["bill"] and sent["amount"] == 15.8


def test_unknown_blocks_only_identical_selection_until_new_information():
    controller = controller_with_payments()
    selection = {"type": "transaction_selection", "merchant": "shop", "amount": 3}
    question = propose("support__ask_client", request=selection)
    result = {"request_type": "transaction_selection", "status": "unknown"}
    state = respond(controller, question, result, 9)
    assert "selection_hint" in state
    with pytest.raises(ValueError, match="unknown"):
        controller.propose(question, 10)
    assert not controller.pending
    other = propose("support__ask_client", request={**selection, "amount": 4})
    respond(controller, other, result, 10)
    with pytest.raises(ValueError, match="unknown"):
        controller.propose(question, 11)
    controller.receive(Incoming(None, None, "New facts", None))
    assert controller.propose(question, 11).calls


def test_candidates_are_not_silently_selected_or_reused():
    evidence = PaymentEvidence()
    evidence.observe("support", "ask_client", accounts(), 1)
    rows = [{"id": k, "execution_account": "007"} for k in ("a", "b")]
    evidence.observe("payments", "get_transactions", rows, 2)
    assert evidence.guidance(True)["match_count"] == 2
    evidence.observe("support", "ask_client", accounts("unknown"), 3)
    assert "wrong_account_matches" not in evidence.guidance(True)
    other = PaymentEvidence()
    other.observe("payments", "get_transactions", rows, 1)
    assert not other.guidance(False)
    assert "wrong_account_matches" not in other.guidance(True)


@pytest.mark.parametrize(
    "change",
    [
        {"currency": "USD"},
        {"amount": "NaN"},
        {"amount": "bad"},
        {"amount": "25"},
        {"amount": "-2"},
        {"status": "processing"},
    ],
)
def test_conditional_subtraction_requires_comparable_posted_amounts(change):
    evidence = PaymentEvidence()
    evidence.observe("support", "ask_client", accounts(), 1)
    base = {"status": "posted", "amount": 10, "currency": "RUB"}
    rows = [
        {**base, "execution_account": "007", "id": "invoice"},
        {**base, "id": "other", "original_transaction_id": "invoice", **change},
    ]
    evidence.observe("payments", "get_transactions", rows, 2)
    (match,) = evidence.guidance(True)["wrong_account_matches"]
    assert "remaining_if_posted_links_are_refunds" not in match
