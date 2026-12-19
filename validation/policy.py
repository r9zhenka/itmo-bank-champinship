"""A deterministic model double for integration tests. Reads only the agent's visible payload."""

import json
from typing import Any


def merged(payload: dict) -> dict:
    """Rebuild the visible state of a scripted planner from append-only exchanges."""
    view = {}
    records = []
    messages = payload["messages"]
    for msg in messages:
        if msg["role"] in ("user", "tool"):
            fragment = json.loads(msg["content"])
            view.update(fragment)
            records.extend(fragment["history"]["records"])
    view["history"]["records"] = records
    return {**payload, "messages": [*messages[:-1], {**messages[-1], "content": json.dumps(view)}]}


def scripted(payload: dict) -> dict:
    view = json.loads(merged(payload)["messages"][-1]["content"])
    records = view["history"]["records"]
    ticket = view["ticket"].casefold()
    results = {item["tool"]: item.get("result") for item in records}

    def choose(name: str, **args: Any) -> dict:
        call = {
            "type": "function",
            "id": f"test_call_{len(records)}",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return {"provider": "offline", "choices": [{"message": message}]}

    def bank(system: str, tool: str, **args: Any) -> dict:
        return choose("bank_call", system_id=system, tool_name=tool, arguments=args)

    if "тариф" in ticket:
        if "list_tariffs" not in results:
            return bank("servicing", "list_tariffs")
    elif view["auth"] == "unverified":
        return choose("authenticate")
    elif view["auth"] == "verified":
        if "карт" in ticket:
            cards = results.get("get_cards")
            if not cards:
                return bank("cards", "get_cards")
            if len(cards) > 1:
                answers = [
                    item["result"]
                    for item in records
                    if item["tool"] == "ask_client"
                    and isinstance(item.get("result"), dict)
                    and item["result"].get("request_type") == "card_last4"
                ]
                if not answers:
                    return bank("support", "ask_client", request={"type": "card_last4"})
                last4 = answers[-1]["data"]["last4"]
                cards = [card for card in cards if card["last4"] == last4]
            if len(cards) == 1 and cards[0]["status"] == "active":
                if "block_card" in results:
                    return bank("cards", "get_cards")
                return bank("cards", "block_card", card_id=cards[0]["id"], reason="lost")
        elif "квитанц" in ticket:
            policy = results.get("get_transfer_policy")
            if not policy:
                return bank("payments", "get_transfer_policy")
            request = results.get("get_transfer_request")
            if not request:
                return bank("payments", "get_transfer_request")
            if request["amount"] <= policy["max_amount"] and request["status"] == "pending":
                if policy["operation"] in results:
                    return bank("payments", "get_transfer_request")
                return bank("payments", policy["operation"], request_id=request["id"])
    return bank("support", "done")
