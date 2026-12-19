"""Offline tests for dynamic discovery, validation and virtual tool projection."""

import json

import pytest

from agent_v2.catalog import Catalog, history_schema, validate_schema
from agent_v2.context import Context


def tool(name, schema=None):
    return {
        "system_id": "custom",
        "tool_name": name,
        "description": "example",
        "input_schema": schema
        or {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "color": {"enum": ["red", "blue"]},
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    }


def test_open_tools_and_customer_injection_boundary():
    catalog = Catalog()
    item = tool("pick_color")
    catalog.observe({"operation": "list_tools"}, {"items": [item]})
    assert catalog.listings["custom", "pick_color"] == "example"
    assert catalog.get("custom", "pick_color") is None
    with pytest.raises(ValueError):
        catalog.resolve("custom__pick_color", {})
    catalog.observe(
        {"operation": "open_tools"},
        {"tools": [item, tool("verify_identity"), tool("find_customer")]},
    )
    [alias] = catalog.virtual_tools()
    assert "customer_id" not in json.dumps(alias)
    assert catalog.get("custom", "pick_color") == tool("pick_color")
    name, args = catalog.resolve(alias["function"]["name"], {"color": "red"})
    assert name == "bank_call"
    assert args == {"system_id": "custom", "tool_name": "pick_color", "arguments": {"color": "red"}}
    with pytest.raises(ValueError, match="customer_id"):
        catalog.validate(name, args)
    args["arguments"]["customer_id"] = "c"
    catalog.validate(name, args)
    assert not Catalog().virtual_tools()


def test_cursor_bound_to_task_and_query():
    first = {"operation": "search_tools", "query": "offers", "system_id": "cards"}
    page = {**first, "cursor": "next"}
    catalog = Catalog()
    catalog.observe(first, {"items": [], "next_cursor": "next"})
    catalog.validate("bank_directory", page)
    with pytest.raises(ValueError, match="cursor"):
        Catalog().validate("bank_directory", page)
    with pytest.raises(ValueError, match="cursor"):
        catalog.validate("bank_directory", {**page, "query": "changed"})


def test_directory_rules_and_duplicate_names():
    for args in [
        {"operation": "open_tools", "tool_names": ["x"]},
        {"operation": "open_tools", "system_id": "x", "tool_names": ["x", "x"]},
        {"operation": "open_tool", "system_id": "x", "tool_names": ["x"]},
        {"operation": "list_systems", "tool_name": "unexpected"},
        {"operation": "search_tools", "query": ""},
    ]:
        with pytest.raises(ValueError):
            Catalog().validate("bank_directory", args)


def test_paginated_read_bounds():
    catalog = Catalog()
    request = {"system_id": "knowledge", "tool_name": "file_read"}
    for start, end in [(0, 99), (2, 1), (9, 109), (True, 9)]:
        with pytest.raises(ValueError):
            catalog.validate(
                "bank_call", {**request, "arguments": {"start_line": start, "end_line": end}}
            )
    catalog.validate("bank_call", {**request, "arguments": {"start_line": 9, "end_line": 108}})


def test_virtual_schema_budget_and_order():
    catalog = Catalog()
    records = [tool(f"op{i}") for i in range(15)]
    catalog.observe({"operation": "open_tools"}, {"items": records})
    visible = catalog.virtual_tools()
    assert len(visible) == 12
    assert visible[0]["function"]["name"] == "custom__op14"
    assert len(json.dumps(visible, ensure_ascii=False)) <= 10000


def test_long_discriminated_request_keeps_validation():
    catalog = Catalog()
    ref = "#/$defs/request"
    schema = {
        "$defs": {
            "request": {
                "type": "object",
                "description": "x" * 11000,
                "required": ["type", "amount"],
                "properties": {
                    "type": {"const": "choice"},
                    "amount": {"type": "number", "exclusiveMinimum": 0, "multipleOf": 0.01},
                },
            }
        },
        "properties": {
            "request": {
                "oneOf": [{"$ref": ref}],
                "discriminator": {"mapping": {"choice": ref}},
            }
        },
    }
    item = tool("ask_client", schema)
    catalog.observe({"operation": "open_tool"}, item)
    context = Context()
    context.add("open_tool", {}, item, projection=history_schema(item))
    record = context.snapshot()["records"][0]
    assert record["partial"] and "choice(amount)" in str(record)
    assert "$defs" not in str(record) and "$defs" in context.recall(1)
    assert catalog.get("custom", "ask_client")["input_schema"] == schema
    [fn] = catalog.virtual_tools()
    assert "choice(amount)" in str(fn)
    args = fn["function"]["parameters"]["properties"]["request"]["properties"]
    assert args["amount"] == {"type": "number"}
    assert "$ref" not in str(fn)
    for amount in ("private", True, -1, 1.025):
        with pytest.raises(ValueError) as exc:
            catalog.validate(
                *catalog.resolve(
                    "custom__ask_client", {"request": {"type": "choice", "amount": amount}}
                )
            )
        assert "private" not in str(exc.value)
    validate_schema(schema, {"request": {"type": "choice", "amount": 1.02}})


def test_schema_nested_types_and_unknown_properties():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "numbers": {
                "type": "array",
                "maxItems": 3,
                "items": {"anyOf": [{"type": "null"}, {"type": "integer", "minimum": 0}]},
            }
        },
    }
    validate_schema(schema, {"numbers": [1, 0, None]})
    for bad in ({"numbers": [True]}, {"numbers": [0] * 4}, {"extra": 0}, {"numbers": [-1]}):
        with pytest.raises(ValueError):
            validate_schema(schema, bad)
    with pytest.raises(ValueError):
        validate_schema({"$ref": "https://example.invalid"}, {})


def test_unresolved_reference_not_exposed():
    catalog = Catalog()
    catalog.observe(
        {"operation": "open_tool"},
        tool("unresolved", {"properties": {"value": {"$ref": "#/absent"}}}),
    )
    assert not catalog.virtual_tools()


def test_tagged_error_shows_missing_fields_without_echoing_values():
    from agent_v2.catalog import validate_schema

    schema = {
        "$defs": {"Selection": {"required": ["type", "amount", "merchant"]}},
        "oneOf": [{"$ref": "#/$defs/Selection"}],
        "discriminator": {"propertyName": "type", "mapping": {"choice": "#/$defs/Selection"}},
    }
    with pytest.raises(ValueError, match="missing amount, merchant"):
        validate_schema(schema, {"type": "choice"})


def test_discovery_survives_compaction_without_promoting_unopened_tools():
    catalog = Catalog()
    catalog.observe(
        {"operation": "list_tools"},
        {"items": [tool("find_customer"), tool("get_orders"), tool("track"), tool("bad name")]},
    )
    catalog.observe({"operation": "open_tool"}, tool("track"))
    assert catalog.discovered(catalog.virtual_tools()) == {"custom": ["get_orders"]}
    assert catalog.get("custom", "get_orders") is None
    assert Catalog().discovered([]) == {}
    catalog.observe(
        {"operation": "list_tools"}, {"items": [tool(f"get_item_{i}") for i in range(1000)]}
    )
    assert len(json.dumps(catalog.discovered([]))) <= 900
