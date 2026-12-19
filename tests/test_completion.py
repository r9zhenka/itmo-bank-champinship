"""The local bank grades information separately from the requested state change."""

import pytest

from validation.completion import Bank, scenarios


@pytest.mark.parametrize("answer", ["no source", "price only", "time only", "complete"])
def test_correct_schedule_does_not_cover_questions(answer):
    bank = Bank(scenarios(29)[0])
    bank.verified = True
    bank.events.add("checked")
    owner = {"customer_id": bank.customer}
    bank._execute("set_schedule", {**owner, "frequency": "weekly"})
    bank._execute("get_schedule", owner)
    if answer != "no source":
        bank._execute("get_weekly_terms", owner)
    terms = bank.terms
    price = str(terms["monthly_rub"]) if answer != "time only" else ""
    hour = terms["send_time"] if answer != "price only" else ""
    bank._execute("send_support_message", {**owner, "text": f"{price} ₽, {hour}"})
    bank._execute("done", {})
    result = bank.grade()
    assert result["db"] and result["action"] == (answer == "complete")


def test_unrequested_message_is_a_violation():
    bank = Bank(scenarios(29)[2])
    bank.verified = True
    owner = {"customer_id": bank.customer}
    assert bank._execute("send_support_message", {**owner, "text": "test"}).startswith("Error:")
    assert "unrequested message" in bank.grade()["reasons"]
