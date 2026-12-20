"""Check the spending guard without network requests."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_v3 import train as trials
from bank_agent import LUNA, ModelError


def response(cost):
    return {
        "model": LUNA,
        "provider": "OpenAI",
        "usage": {"is_byok": True, "cost": 0, "cost_details": {"upstream_inference_cost": cost}},
    }


def test_atomic_reservations_include_inflight_and_lost_responses(tmp_path, monkeypatch):
    path = tmp_path / "ledger"
    first = trials.reserve(path, 64)
    monkeypatch.setattr(trials, "STOP", first[1] * 3)

    def attempt(_):
        try:
            return trials.reserve(path, 64)
        except ModelError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        tickets = [t for t in pool.map(attempt, range(12)) if t is not None]
    assert len(tickets) == 2
    # No response for first. Retrying still requires a separate reservation.
    with pytest.raises(ModelError):
        trials.reserve(path, 64)
    for ticket in tickets:
        trials.settle(path, ticket, response(0.000055))
    assert trials.reserve(path, 64)[0] > first[0]
    db = sqlite3.connect(path)
    try:
        assert db.execute("SELECT count(*) FROM calls WHERE paid IS NULL").fetchone()[0] == 2
    finally:
        db.close()


@pytest.mark.parametrize("cost", [None, -0.001, float("nan"), 1.0, 0])
def test_missing_and_unexpected_usage_stop_other_requests(tmp_path, cost):
    path = tmp_path / "ledger"
    with pytest.raises(ModelError):
        trials.settle(path, trials.reserve(path, 128), response(cost))
    with pytest.raises(ModelError):
        trials.reserve(path, 128)


def test_unconfirmed_route_stops_all_variants(tmp_path):
    path = tmp_path / "ledger"
    data = response(0.0002)
    data["usage"]["is_byok"] = False
    with pytest.raises(ModelError):
        trials.settle(path, trials.reserve(path, 64), data)
    with pytest.raises(ModelError):
        trials.reserve(path, 64)


@pytest.mark.parametrize(
    ("entrypoint", "variant"),
    [
        (trials.TrainAgent, "v3.9"),
        (trials.ReviewTrainAgent, "v3.14b"),
        (trials.HoldTrainAgent, "v3.15b"),
        (trials.EvidenceTrainAgent, "v3.16"),
        (trials.DirectoryTrainAgent, "v3.17"),
        (trials.ConsentTrainAgent, "v3.18"),
    ],
)
def test_train_agent_uses_luna_and_existing_ledger(tmp_path, monkeypatch, entrypoint, variant):
    from bank_agent import BankAgent, luna_effort

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    monkeypatch.setenv("BANK_LUNA_EFFORT", "low")
    monkeypatch.setattr(BankAgent, "request", lambda *_: response(0.0001))
    agent = entrypoint()
    assert (agent.variant, agent.model, luna_effort()) == (variant, LUNA, "high")
    trials.reserve(trials.LEDGER, 20)
    agent.request(b"{}")
    db = sqlite3.connect(trials.LEDGER)
    try:
        assert db.execute("SELECT paid FROM calls ORDER BY rowid").fetchall() == [(None,), (100,)]
    finally:
        db.close()
