"""Directory pagination contract for the model and the simulated bank."""

import json
import re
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
        ("v3.16", LIST, 1),
        ("v3.9", SEARCH, RULES["max_turns"] - 4),
    ):
        controller = directory(variant)
        page(controller, index, query, query, RAW)
        assert controller.automatic(index + 1) is None


def receive_listing(controller, turn, expected, items, cursor):
    (call,) = turn.calls
    assert call["name"] == "bank_directory" and call["arguments"] == expected
    result = {"items": items, "next_cursor": cursor}
    controller.receive(Incoming(None, {call["id"]: json.dumps(result)}, None, None))


@pytest.mark.parametrize(
    ("query", "pages"), [(LIST, 5), ({"operation": "list_systems"}, 5), (SEARCH, 3)]
)
def test_v317_metadata_prefetch_is_bounded(query, pages):
    controller = directory("v3.17")
    controller.payload({}, "system", 0)
    turn = controller.propose(propose("bank_directory", **query), 0)
    for i in range(pages):
        expected = {**query, "cursor": RAW + str(i)} if i else query
        item = {"description": f"Description of capability {i}."}
        if query["operation"] == "list_systems":
            item.update(system_id=f"subsystem_{i}", name=f"Subsystem {i}")
        else:
            item.update(system_id=query["system_id"], tool_name=f"capability_{i}")
        receive_listing(controller, turn, expected, [item], RAW + str(i + 1))
        turn = controller.automatic(i + 1)
    assert turn is None
    payload = controller.payload({}, "system", pages)
    assert RAW not in json.dumps(payload)
    text = payload["messages"][-1]["content"]
    for i in range(pages):
        name = f"subsystem_{i}" if query["operation"] == "list_systems" else f"capability_{i}"
        assert name in text and f"Description of capability {i}." in text
    if query == LIST:
        (alias,) = re.findall(r'"next_cursor"\s*:\s*"(page_\d+)"', text)
        assert re.findall(r"page_\d+", text) == [alias]
        other = {**LIST, "system_id": "different"}
        with pytest.raises(ValueError):
            controller.propose(propose("bank_directory", **other, cursor=alias), pages)
        manual = controller.propose(propose("bank_directory", **LIST, cursor=alias), pages)
        receive_listing(controller, manual, {**LIST, "cursor": RAW + str(pages)}, [], None)
        assert controller.automatic(pages + 1) is None


def test_v317_listed_tools_reach_the_model_once_without_intermediate_cursors():
    controller = directory("v3.17")
    before = json.dumps(controller.payload({}, "system", 0)["messages"])
    first = controller.propose(propose("bank_directory", **LIST), 0)
    description = "Read the full record. " * 15 + "Requires explicit consent."
    old = dict(system_id="payments", tool_name="inspect_transfer", description=description)
    new = dict(system_id="payments", tool_name="export_transfer", description="Send a receipt.")
    receive_listing(controller, first, LIST, [old], RAW)
    second = controller.automatic(1)
    receive_listing(controller, second, {**LIST, "cursor": RAW}, [old, new], None)
    assert controller.automatic(2) is None
    payload = controller.payload({}, "system", 2)
    assert json.dumps(payload["messages"][:2]) == before
    content = json.dumps(json.loads(payload["messages"][-1]["content"]), ensure_ascii=False)
    assert "payments" in content and RAW not in content and "page_" not in content
    for item in (old, new):
        assert content.count(item["tool_name"]) == 1
        assert content.count(item["description"]) == 1
        assert controller.catalog.get("payments", item["tool_name"]) is None
    assert controller.payload({}, "system", 3) == payload


@pytest.mark.parametrize("loop", [True, False])
def test_v317_list_stops_at_cycle_or_five_remaining_turns(loop):
    controller = directory("v3.17")
    start = 0 if loop else RULES["max_turns"] - 7
    first = controller.propose(propose("bank_directory", **LIST), start)
    receive_listing(controller, first, LIST, [], RAW)
    second = controller.automatic(start + 1)
    receive_listing(controller, second, {**LIST, "cursor": RAW}, [], RAW if loop else RAW + "2")
    assert controller.automatic(start + 2) is None


def test_v317_shares_twelve_extra_pages_across_queries():
    controller = directory("v3.17")
    controller.payload({}, "system", 0)
    index = 0
    for n in range(4):
        query = {**LIST, "system_id": f"bank_{n}"}
        turn = controller.propose(propose("bank_directory", **query), index)
        for i in range(5 if n < 3 else 1):
            expected = {**query, "cursor": RAW + str(i)} if i else query
            receive_listing(controller, turn, expected, [], RAW + str(i + 1))
            index += 1
            turn = controller.automatic(index)
        assert turn is None
        controller.payload({}, "system", index)


def test_v317_empty_search_does_not_charge_a_skipped_page():
    controller = directory("v3.17")
    controller.payload({}, "system", 0)
    for i in range(13):
        query = {**SEARCH, "query": f"not_found_{i}"}
        page(controller, i, query, query, None)
        assert controller.automatic(i + 1) is None
    turn = controller.propose(propose("bank_directory", **LIST), 13)
    receive_listing(controller, turn, LIST, [], RAW)
    assert controller.automatic(14).calls[0]["arguments"] == {**LIST, "cursor": RAW}


def test_v317_conflicting_descriptions_are_not_silently_merged():
    controller = directory("v3.17")
    controller.payload({}, "system", 0)
    first = controller.propose(propose("bank_directory", **LIST), 0)
    item = dict(system_id="payments", tool_name="get_receipt", description="Public summary")
    receive_listing(controller, first, LIST, [item], RAW)
    other = {**item, "description": "Available only after authentication"}
    receive_listing(controller, controller.automatic(1), {**LIST, "cursor": RAW}, [other], None)
    assert controller.automatic(2) is None
    text = controller.payload({}, "system", 2)["messages"][-1]["content"]
    assert RAW not in text and item["description"] in text and other["description"] in text
