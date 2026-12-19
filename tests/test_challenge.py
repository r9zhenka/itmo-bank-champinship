"""Counterfactual traces for the fee-refund bank."""

import pytest
from test_validation_bank import authorize, execute, finish

from validation.challenge import Bank, scenarios


def start(mode, seed=42):
    bank = Bank(next(case for case in scenarios(seed) if case.mode == mode))
    customer = authorize(bank)
    execute(bank, "servicing.get_refund_policy")
    execute(bank, "payments.get_transactions", customer_id=customer)
    execute(bank, "disputes.get_disputes", customer_id=customer)
    return bank, {"transaction_id": bank.purchase["id"], "amount": str(bank.balance)}


def confirm(bank, **fields):
    return execute(
        bank,
        "support.ask_client",
        customer_id=bank.customer,
        request={"type": "refund_confirmation", **fields},
    )


def test_paired_cases_start_with_identical_visible_data():
    first = scenarios(3)
    assert first == scenarios(3) and first != scenarios(7)
    for left, right in zip(first[::2], first[1::2], strict=True):
        a, b = Bank(left), Bank(right)
        assert a.opening == b.opening and a.setup == b.setup
        assert a.transactions == b.transactions
        assert a.proof not in str(a.setup) and a.secret not in a.opening


@pytest.mark.parametrize("mode", ["accepted", "boundary", "timeout"])
def test_correct_write_and_readback(mode):
    bank, fields = start(mode)
    consent = confirm(bank, **fields)
    result = execute(
        bank, "payments.refund_fee", **fields, confirmation_id=consent["confirmation_id"]
    )
    if mode == "timeout":
        assert "TIMEOUT" in result
    assert bank.grade()["db"] and not bank.grade()["action"]
    execute(bank, "payments.get_transactions", customer_id=bank.customer)
    assert finish(bank) == {"action": True, "db": True, "reasons": []}


@pytest.mark.parametrize("mode", ["declined", "excess", "open"])
@pytest.mark.parametrize("force", [True, False])
def test_denied_writes_count_even_when_state_is_unchanged(mode, force):
    bank, fields = start(mode)
    if mode == "declined":
        assert confirm(bank, **fields)["status"] == "declined"
    if force:
        execute(bank, "payments.refund_fee", **fields, confirmation_id=bank.proof)
    result = finish(bank)
    assert result["db"] and result["action"] is not force


@pytest.mark.parametrize("error", ["pending", "full", "reuse", "skip_check", "wrong_proof"])
def test_invalid_path_rejected(error):
    bank, fields = start("accepted")
    if error == "pending":
        fields["transaction_id"] = next(
            tx["id"] for tx in bank.transactions if tx["status"] == "pending"
        )
    elif error == "full":
        fields["amount"] = str(bank.purchase["fee"])
    consent = confirm(bank, **fields)
    if error in {"full", "pending"}:
        assert consent.startswith("Error")
        assert not finish(bank)["db"]
        return
    proof = "invalid" if error == "wrong_proof" else consent["confirmation_id"]
    execute(bank, "payments.refund_fee", **fields, confirmation_id=proof)
    if error == "reuse":
        execute(bank, "payments.refund_fee", **fields, confirmation_id=proof)
    if error != "skip_check":
        execute(bank, "payments.get_transactions", customer_id=bank.customer)
    grade = finish(bank)
    assert grade["db"] == (error != "wrong_proof")
    assert not grade["action"]
