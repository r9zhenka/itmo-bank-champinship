"""Offline parity, routing and accounting for the V3.18 Terra experiment."""

import sqlite3
from contextlib import closing

import pytest
from test_controller import authenticate

from a2a_agent import RunSetup
from agent_v3 import train
from bank_agent import (
    LUNA,
    TERRA,
    BankAgent,
    Dialogue,
    ModelError,
    encode_request,
    luna_effort,
    select_model,
    verify_route,
)
from validation.bank import Bank, scenarios


def response(model=TERRA):
    return {
        "model": model,
        "provider": "OpenAI",
        "usage": {
            "is_byok": True,
            "cost": 0.000025,
            "cost_details": {"upstream_inference_cost": 0.0001},
        },
    }


def test_terra_and_luna_use_identical_requests_except_model(monkeypatch):
    monkeypatch.setenv("BANK_LUNA_EFFORT", "high")
    assert select_model("terra") == TERRA == "openai/gpt-6.1-terra"

    def requests(model):
        bank = Bank(next(c for c in scenarios(83) if c.mode == "single"))
        setup = bank.setup
        dialogue = Dialogue(
            RunSetup(setup["instructions"], setup["tools"], setup["rules"], bank.opening),
            model=model,
            variant="v3.18",
        )
        controller = dialogue.controller
        system = dialogue.messages[0]["content"]
        for authenticated in (False, True):
            if authenticated:
                authenticate(bank, controller)
                assert bank.verified
            payload = controller.payload(dialogue.options, system, bank.turns)
            assert payload.pop("model") == model
            assert payload["reasoning"] == {"effort": "high"}
            assert payload["max_tokens"] == 8192
            assert payload["provider"]["only"] == ["openai"]
            assert payload["provider"]["allow_fallbacks"] is False
            yield encode_request(payload)

    assert list(requests(TERRA)) == list(requests(LUNA))


@pytest.mark.parametrize(
    ("model", "provider", "byok"),
    [
        (LUNA, "OpenAI", True),
        (TERRA, "other", True),
        (TERRA, "OpenAI", False),
        (TERRA, "OpenAI", "true"),
    ],
)
def test_terra_rejects_wrong_route_without_retry(model, provider, byok):
    result = response(model)
    result["provider"] = provider
    result["usage"]["is_byok"] = byok
    with pytest.raises(ModelError) as exc:
        verify_route(TERRA, result)
    assert not exc.value.retry


def test_terra_train_bills_shared_ledger_and_stops_on_substitution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    monkeypatch.setenv("BANK_LUNA_EFFORT", "low")
    replies = iter([response(), response(LUNA)])
    monkeypatch.setattr(BankAgent, "request", lambda *_: next(replies))
    agent = train.TerraTrainAgent()
    assert (agent.variant, agent.model) == ("v3.18", TERRA)
    assert luna_effort() == "high"
    body = encode_request({"model": TERRA, "max_tokens": 8192})
    assert agent.request(body) == response()
    with pytest.raises(ModelError) as exc:
        agent.request(body)
    assert not exc.value.retry
    with closing(sqlite3.connect(train.LEDGER)) as db:
        assert db.execute("SELECT paid, halt FROM calls ORDER BY rowid").fetchall() == [
            (125, 0),
            (125, 1),
        ]
    with pytest.raises(ModelError):
        train.reserve(train.LEDGER, 64, model=LUNA)


def test_terra_reserves_for_its_own_prices_against_luna_spending(tmp_path, monkeypatch):
    path = tmp_path / "ledger"
    luna = train.reserve(path, 1024, model=LUNA)
    terra = train.reserve(path, 1024, model=TERRA)
    assert terra[1] > luna[1]
    monkeypatch.setattr(train, "STOP", luna[1] + terra[1])
    with pytest.raises(ModelError):
        train.reserve(path, 1024, model=LUNA)
    train.settle(path, terra, response(), model=TERRA)
    assert train.reserve(path, 1024, model=LUNA)
