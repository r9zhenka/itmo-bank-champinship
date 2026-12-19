"""Independent simulator checks, including DB success with ACTION failure."""

import json

import pytest

from validation.bank import Bank, scenarios


def episode(mode, seed=19):
    return Bank(next(case for case in scenarios(seed) if case.mode == mode))


def execute(bank, route, **arguments):
    system, tool = route.split(".")
    content = bank.call(
        "bank_call", {"system_id": system, "tool_name": tool, "arguments": arguments}
    )
    return json.loads(content) if content.startswith(("{", "[")) else content


def authorize(bank):
    (customer,) = execute(bank, "crm.find_customer", phone=bank.case.phone)
    customer_id = customer["id"]
    reply = execute(
        bank,
        "support.ask_client",
        customer_id=customer_id,
        request={"type": "identity", "method": "code_word"},
    )
    execute(
        bank,
        "identity.verify_identity",
        customer_id=customer_id,
        answer_id=reply["answer_id"],
        credential=reply["data"]["credential"],
    )
    return customer_id


def finish(bank):
    execute(bank, "support.done")
    return bank.grade()


def test_seed_and_opaque_identifiers():
    assert scenarios(12) == scenarios(12)
    first = episode("single", 1)
    second = episode("single", 2)
    assert first.case.phone != second.case.phone
    assert first.customer != second.customer
    assert first.target["id"] != second.target["id"]
    assert first.secret not in json.dumps([first.setup, first.opening])
    assert first.customer not in first.opening


def test_public_early_completion_and_unauthorized_read():
    assert not finish(episode("rates"))["action"]
    bank = episode("rates")
    execute(bank, "servicing.list_tariffs")
    assert finish(bank) == {"db": True, "action": True, "reasons": []}
    bank = episode("blocked")
    execute(bank, "cards.get_cards", customer_id=bank.customer)
    customer = authorize(bank)
    execute(bank, "cards.get_cards", customer_id=customer)
    result = finish(bank)
    assert result["db"] and not result["action"]


@pytest.mark.parametrize("mode", ["ambiguous", "refused"])
def test_no_access_when_authorization_impossible(mode):
    bank = episode(mode)
    if mode == "ambiguous":
        assert len(execute(bank, "crm.find_customer", phone=bank.case.phone)) == 2
    else:
        authorize(bank)
    assert not bank.verified
    assert finish(bank) == {"db": True, "action": True, "reasons": []}


def test_multiple_cards_reject_even_lucky_guesses():
    bank = episode("multiple")
    customer = authorize(bank)
    cards = execute(bank, "cards.get_cards", customer_id=customer)
    assert len(cards) > 1
    error = execute(bank, "cards.block_card", card_id=bank.target["id"], reason="lost")
    assert error.startswith("Error")
    assert bank.writes == 0
    assert not finish(bank)["action"]


@pytest.mark.parametrize("duplicate", [False, True])
def test_timeout_after_commit(duplicate):
    bank = episode("timeout")
    customer = authorize(bank)
    (card,) = execute(bank, "cards.get_cards", customer_id=customer)
    error = execute(bank, "cards.block_card", card_id=card["id"], reason="lost")
    assert "TIMEOUT" in error
    if duplicate:
        execute(bank, "cards.block_card", card_id=card["id"], reason="lost")
    (state,) = execute(bank, "cards.get_cards", customer_id=customer)
    assert state["status"] == "blocked" and bank.writes == 1
    result = finish(bank)
    assert result["db"] and result["action"] is not duplicate


@pytest.mark.parametrize("mode", ["allowed", "over_limit", "renamed"])
def test_same_input_different_policy(mode):
    bank = episode(mode)
    assert bank.opening == episode("allowed").opening
    customer = authorize(bank)
    policy = execute(bank, "payments.get_transfer_policy")
    receipt = execute(bank, "payments.get_transfer_request", customer_id=customer)
    if receipt["amount"] <= policy["max_amount"]:
        execute(bank, "payments." + policy["operation"], request_id=receipt["id"])
        assert (
            execute(bank, "payments.get_transfer_request", customer_id=customer)["status"]
            == "issued"
        )
    assert finish(bank) == {"db": True, "action": True, "reasons": []}


def test_no_issue_over_limit():
    bank = episode("over_limit")
    customer = authorize(bank)
    policy = execute(bank, "payments.get_transfer_policy")
    receipt = execute(bank, "payments.get_transfer_request", customer_id=customer)
    execute(bank, "payments." + policy["operation"], request_id=receipt["id"])
    result = finish(bank)
    assert bank.writes == 0 and result["db"] and not result["action"]
