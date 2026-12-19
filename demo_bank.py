"""Run a synthetic ticket through the real A2A service, with no competition submission."""

import argparse
import json

from a2a_agent import AgentService, text_part
from bank_agent import BankAgent, Obj
from report_runs import main as report

TOOL = {
    "type": "function",
    "function": {
        "name": "ticket_status",
        "description": "Read the authenticated customer's support ticket by reference.",
        "parameters": {
            "type": "object",
            "properties": {"reference": {"type": "string"}},
            "required": ["reference"],
        },
    },
}
SETUP = {
    "kind": "run_setup",
    "instructions": (
        "The customer is authenticated. Check ticket_status exactly once with the supplied "
        "reference, then tell the customer the status in Russian. Do not change any data."
    ),
    "tools": [TOOL],
    "rules": {"channels": ["tools", "user_messages"], "max_turns": 2, "run_timeout": "120s"},
}


def simulate(payload: Obj) -> Obj:
    if payload["messages"][-1]["role"] == "tool":
        message = {"role": "assistant", "content": "Обращение DEMO-17 в работе."}
    else:
        call = {
            "type": "function",
            "id": "demo_call",
            "function": {"name": "ticket_status", "arguments": '{"reference":"DEMO-17"}'},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {"provider": "offline", "choices": [{"message": message}]}


def run(agent: BankAgent) -> str:
    service = AgentService(agent)
    task_id = None

    def send(data: Obj, text: str | None = None) -> Obj:
        parts = [{"kind": "data", "data": data}]
        if text:
            parts.append(text_part(text))
        message = {"role": "user", "kind": "message", "messageId": data["kind"], "parts": parts}
        if task_id:
            message["taskId"] = task_id
        final = list(service.message_stream({"message": message}, None))[-1]
        if final["status"]["state"] == "failed":
            raise RuntimeError("Agent failed. See the error event in the local log.")
        return final

    first = send(SETUP, "Здравствуйте! Подскажите статус моего обращения DEMO-17.")
    task_id = first["taskId"]
    reason = "canceled"
    try:
        part = first["status"]["message"]["parts"][0]
        calls = part.get("data", {}).get("calls", [])
        if not calls or calls[0]["name"] != "ticket_status":
            raise RuntimeError("Expected a ticket_status call")
        call = calls[0]
        if call["arguments"] != {"reference": "DEMO-17"}:
            raise RuntimeError("Unexpected ticket reference")
        result = {"call_id": call["id"], "content": json.dumps({"status": "in_progress"})}
        second = send({"kind": "tool_results", "results": [result]})
        reply = second["status"]["message"]["parts"][0].get("text")
        if not reply:
            raise RuntimeError("Expected a reply after the tool result")
        reason = "done"
        return reply
    finally:
        if service.tasks_held():
            send({"kind": "run_end", "reason": reason})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use paid OpenRouter requests")
    args = parser.parse_args()
    print("Synthetic ticket /", "OpenRouter" if args.live else "offline simulation")
    agent = BankAgent(simulate=None if args.live else simulate, demo=True)
    try:
        print(run(agent))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    finally:
        report([str(agent.directory)])
