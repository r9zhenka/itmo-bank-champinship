"""Directory pagination contract for the model and the simulated bank."""

import json
from itertools import pairwise

import pytest
from test_controller import propose

from a2a_agent import Incoming, RunSetup
from agent_v3.controller import Controller
from validation.bank import RULES, STRING, advertised_tools

LIST = {"operation": "list_tools", "system_id": "payments"}
SEARCH = {"operation": "search_tools", "system_id": "cards", "query": "limit"}
RAW = "opaque-bank-cursor-" + "aB09" * 45


def directory(variant):
    tools = advertised_tools()
    directory_tool = next(t for t in tools if t["function"]["name"] == "bank_directory")
    directory_tool["function"]["parameters"]["properties"]["cursor"] = STRING
    return Controller(RunSetup("Directory", tools, dict(RULES), ""), variant=variant)


def page(controller, index, query, wire, next_cursor):
    turn = controller.propose(propose("bank_directory", **query), index)
    (call,) = turn.calls
    assert call["name"] == "bank_directory"
    assert call["arguments"] == wire
    result = {"items": [], "next_cursor": next_cursor}
    controller.receive(Incoming(None, {call["id"]: json.dumps(result)}, None, None))
    payload = controller.payload({}, "system", index + 1)
    entry = json.loads(payload["messages"][-1]["content"])["history"]["records"][-1]
    return entry["result"]["next_cursor"], payload


def test_v37_interleaved_queries_keep_their_own_pages_and_hide_wire_cursors():
    controller = directory("v3.7")
    controller.payload({}, "system", 0)
    first, _ = page(controller, 0, LIST, LIST, RAW + "1")
    second, _ = page(controller, 1, SEARCH, SEARCH, RAW + "2")
    third, _ = page(
        controller, 2, {**LIST, "cursor": first}, {**LIST, "cursor": RAW + "1"}, RAW + "3"
    )
    for alias in (first, second, third):
        assert isinstance(alias, str) and 0 < len(alias) < len(RAW) // 2
    end, _ = page(
        controller, 3, {**SEARCH, "cursor": second}, {**SEARCH, "cursor": RAW + "2"}, None
    )
    assert end is None
    end, payload = page(
        controller, 4, {**LIST, "cursor": third}, {**LIST, "cursor": RAW + "3"}, None
    )
    assert end is None
    assert RAW not in json.dumps(payload)
    assert controller.payload({}, "system", 5) == payload


def test_v37_cursor_is_bound_to_the_query_and_episode():
    controller = directory("v3.7")
    other = directory("v3.7")
    alias, _ = page(controller, 0, SEARCH, SEARCH, RAW)
    for target, query in (
        (controller, {**SEARCH, "query": "different"}),
        (controller, {**SEARCH, "system_id": "payments"}),
        (controller, LIST),
        (other, SEARCH),
    ):
        with pytest.raises(ValueError):
            target.propose(propose("bank_directory", **query, cursor=alias), 1)
        assert target.pending is None
    end, payload = page(controller, 1, {**SEARCH, "cursor": alias}, {**SEARCH, "cursor": RAW}, None)
    assert end is None and RAW not in json.dumps(payload)


def test_v36_retains_the_original_cursor():
    controller = directory("v3.6")
    cursor, _ = page(controller, 0, LIST, LIST, RAW)
    assert cursor == RAW
    end, _ = page(controller, 1, {**LIST, "cursor": cursor}, {**LIST, "cursor": RAW}, None)
    assert end is None


def test_search_prefetch_bounds_and_cursor_history():
    controller = directory("v3.9")
    initial = controller.payload({}, "system", 0)
    turn = controller.propose(propose("bank_directory", **SEARCH), 0)
    for i in range(3):
        (call,) = turn.calls
        expected = {**SEARCH, "cursor": RAW + str(i)} if i else SEARCH
        assert call["name"] == "bank_directory" and call["arguments"] == expected
        result = {"items": [], "next_cursor": RAW + str(i + 1)}
        controller.receive(Incoming(None, {call["id"]: json.dumps(result)}, None, None))
        turn = controller.automatic(i + 1)
    assert turn is None
    payload = controller.payload({}, "system", 3)
    assert payload["messages"][:2] == initial["messages"]
    records = json.loads(payload["messages"][-1]["content"])["history"]["records"]
    assert len(records) == 3 and RAW not in json.dumps(payload)
    for prev, cur in pairwise(records):
        assert prev["result"]["next_cursor"] == cur["args"]["cursor"]


def test_prefetch_scope_and_remaining_turns():
    for variant, query, index in (
        ("v3.8", SEARCH, 1),
        ("v3.9", LIST, 1),
        ("v3.9", SEARCH, RULES["max_turns"] - 4),
    ):
        controller = directory(variant)
        page(controller, index, query, query, RAW)
        assert controller.automatic(index + 1) is None
