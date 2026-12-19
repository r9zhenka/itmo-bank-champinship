"""Exercise A2A and HTTP serialization without contacting OpenRouter."""

import gzip
import json
from io import BytesIO

from client import (
    calls_of,
    end_message,
    exchange,
    last_parts,
    opening,
    post,
    results_message,
    send_to,
    serving_service,
    stream,
    texts,
    user_message,
)

import bank_agent


def test_round_trip(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-local-fake")
    requests = []
    details = [{"type": "reasoning.encrypted", "data": "payload"}]
    call = {
        "id": "abc",
        "type": "function",
        "function": {"name": "find_order", "arguments": '{"order_id":"A-1001"}'},
    }
    replies = iter(
        [
            {"content": None, "reasoning_details": details, "tool_calls": [call, call]},
            {"content": "Found"},
            {"content": None, "tool_calls": [{**call, "id": "xyz"}]},
        ]
    )

    def server(request, timeout):
        assert request.full_url == bank_agent.URL
        assert request.get_header("Authorization") == "Bearer sk-local-fake"
        assert timeout > 0
        folder = agent.directory / "inputs" / "llm" / "task_1"
        snapshot = folder / f"turn_{len(requests):03d}_attempt_1.json.gz"
        assert gzip.decompress(snapshot.read_bytes()) == request.data
        assert snapshot.stat().st_mode & 0o077 == 0
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps({"choices": [{"message": next(replies)}]}).encode())

    monkeypatch.setattr(bank_agent, "urlopen", server)
    agent = bank_agent.BankAgent()
    with serving_service(agent) as (port, _, _):
        first = exchange(port, opening())
        assert calls_of(first) == [
            {"id": "abc", "name": "find_order", "arguments": {"order_id": "A-1001"}}
        ]
        second = exchange(port, send_to(first, results_message({"abc": "OK"})))
        assert texts(last_parts(second)) == ["Found"]
        exchange(port, send_to(first, user_message("Check again")))
        stream(port, send_to(first, end_message("done", {"xyz": "final result"})))

    assert not agent.dialogues
    snapshots = sorted((agent.directory / "inputs" / "a2a").glob("*.json"))
    assert len(snapshots) == 4
    assert json.loads(snapshots[0].read_bytes())["params"] == opening()
    assert b"final result" in snapshots[-1].read_bytes()
    assert requests[0]["provider"] == {"only": ["relace/prime"], "allow_fallbacks": False}
    assert requests[0]["reasoning"] == {"enabled": True}
    assert requests[0]["parallel_tool_calls"] is False
    assert requests[1]["messages"][-2]["reasoning_details"] == details
    assert requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "abc", "content": "OK"}
    assert requests[2]["messages"][-1] == {"role": "user", "content": "Check again"}
    log = (agent.directory / f"{first['taskId']}.jsonl").read_text()
    assert "sk-local-fake" not in log
    assert "final result" in log
    assert json.loads(log.splitlines()[-1])["reason"] == "done"


def test_no_user_channel(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-local-fake")

    def invalid_answer(key, body):
        assert key and json.loads(body)["tool_choice"] == "required"
        return {"choices": [{"message": {"content": "no tool"}}]}

    monkeypatch.setattr(bank_agent, "complete", invalid_answer)
    agent = bank_agent.BankAgent()
    with serving_service(agent) as (port, _, _):
        result = exchange(port, opening({"channels": ["tools"]}))
    assert result["status"]["state"] == "failed"
    assert not agent.dialogues


def test_demo_offline(monkeypatch, tmp_path):
    import demo_bank

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    agent = bank_agent.BankAgent(simulate=demo_bank.simulate, demo=True)
    assert "DEMO-17" in demo_bank.run(agent)
    rows = [
        json.loads(line) for line in (agent.directory / "task_1.jsonl").read_text().splitlines()
    ]
    assert [row["event"] for row in rows] == [
        "platform",
        "setup",
        "response",
        "assistant",
        "platform",
        "input",
        "response",
        "assistant",
        "end",
    ]
    assert rows[5]["message"]["tool_call_id"] == "demo_call"
    assert rows[-1]["reason"] == "done"
    assert rows[4]["previous_reply"]["role"] == "agent"
    assert rows[-1]["previous_reply"]["parts"][0]["text"] == "Обращение DEMO-17 в работе."
    case = json.loads((agent.directory / "task_1.case.json").read_text())
    assert case["operations"][0]["result"] == {"status": "in_progress"}
    assert case["customer_fields"] == []
    assert (agent.directory / "task_1.jsonl").stat().st_mode & 0o077 == 0


def test_env_key_and_unauthorized(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text('export OPENROUTER_API_KEY="sk-secret"\n')
    assert bank_agent.api_key() == "sk-secret"
    attempts = []

    def unauthorized(request, timeout):
        assert request.get_header("Authorization") == "Bearer sk-secret" and timeout
        attempts.append(1)
        raise bank_agent.HTTPError(request.full_url, 401, "private", {}, BytesIO(b"private"))

    monkeypatch.setattr(bank_agent, "urlopen", unauthorized)
    agent = bank_agent.BankAgent()
    with serving_service(agent) as (port, _, _):
        final = exchange(port, opening())
    assert final["status"]["state"] == "failed"
    log = (agent.directory / "task_1.jsonl").read_text()
    assert "401" in log and "private" not in log and "sk-secret" not in log
    assert len(attempts) == 1


def test_retry_then_tool(monkeypatch, tmp_path):
    import demo_bank

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret")
    monkeypatch.setattr(bank_agent.time, "sleep", lambda _: None)
    requests = []

    def model(request, timeout):
        assert timeout
        payload = json.loads(request.data)
        requests.append(payload)
        if len(requests) == 1:
            return BytesIO(b'{"error":{"code":429,"message":"private"}}')
        return BytesIO(json.dumps(demo_bank.simulate(payload)).encode())

    monkeypatch.setattr(bank_agent, "urlopen", model)
    agent = bank_agent.BankAgent()
    assert "DEMO-17" in demo_bank.run(agent)
    assert len(requests) == 3 and requests[0] == requests[1]
    folder = agent.directory / "inputs" / "llm" / "task_1"
    assert len(list(folder.glob("*.gz"))) == 3
    assert (
        json.loads(gzip.decompress((folder / "turn_000_attempt_2.json.gz").read_bytes()))
        == requests[1]
    )
    log = (agent.directory / "task_1.jsonl").read_text()
    assert '"event": "retry"' in log and "429" in log and "private" not in log
    assert log.count('"event": "assistant"') == 2


def test_bad_arguments_never_reach_platform(monkeypatch, tmp_path):
    import demo_bank

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bank_agent.time, "sleep", lambda _: None)

    def broken(payload):
        reply = demo_bank.simulate(payload)
        reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
        return reply

    agent = bank_agent.BankAgent(simulate=broken)
    with serving_service(agent) as (port, _, _):
        form = opening()
        form["message"]["parts"][0]["data"]["tools"] = [demo_bank.TOOL]
        final = exchange(port, form)
    assert final["status"]["state"] == "failed"
    log = (agent.directory / "task_1.jsonl").read_text()
    assert "Missing required tool argument" in log
    assert '"event": "assistant"' not in log
    assert log.count('"event": "retry"') == 1


def test_raw_input_before_parsing_and_no_http_secrets(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret")
    agent = bank_agent.BankAgent()
    headers = {"Authorization": "Bearer header-secret", "Cookie": "session=private"}
    raw = b'  {"jsonrpc":"2.0", "id":7, "method":"tasks/cancel","extra":[1,2]}\n'
    with serving_service(agent) as (port, _, _):
        post(port, raw, headers)
        post(port, b"not-json-\xff", headers)
        post(port, b'{"key":"sk-test-secret"}', headers)
    files = list((agent.directory / "inputs" / "a2a").glob("*.json"))
    assert all(f.stat().st_mode & 0o077 == 0 for f in files)
    assert {f.read_bytes() for f in files} == {raw, b"not-json-\xff", b'{"key":"[REDACTED]"}'}
