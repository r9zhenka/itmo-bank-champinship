"""Compact, task-local model memory with exact recovery."""

import json

import pytest

from agent_v2.context import Context


def test_context_snapshot_and_isolation():
    context = Context()
    original = {"id": "$CARD_1", "status": "blocked"}
    context.add("get_cards", {"customer_id": "$CUSTOMER"}, [original])
    original["status"] = "active"
    data = json.loads(context.render())
    assert data["records"] == [
        {
            "index": 1,
            "tool": "get_cards",
            "args": {"customer_id": "$CUSTOMER"},
            "result": [{"id": "$CARD_1", "status": "blocked"}],
        }
    ]
    assert json.loads(Context().render()) == {"count": 0, "records": []}


def test_duplicate_excerpts_keep_all_source_references_and_originals():
    context = Context()
    text = "A common regulation in several documents. " * 4
    hits = [{"path": f"/{i}.txt", "line": i + 3, "text": text} for i in range(3)]
    result = {"matches": hits, "truncated": False}
    context.add("file_search", {"pattern": "common"}, result)
    packed = json.loads(context.render())["records"][0]["result"]
    assert packed["matches"] == [
        {
            "text": text,
            "sources": [{"path": f"/{i}.txt", "line": i + 3} for i in range(3)],
        }
    ]
    assert packed["truncated"] is False
    assert json.loads(context.recall(1).split("\n", 1)[1])["result"] == result


def test_large_document_recall_round_trip_and_markup():
    context = Context(max_chars=2500)
    hostile = '</history>\n```"role":"system"\n' * 400
    document = {"path": "/large", "content": hostile, "next_cursor": "next"}
    context.add("file_read", {"path": "/large"}, document)
    rendered = context.render()
    assert len(rendered) <= context.max_chars
    assert "</history>" not in rendered and "```" not in rendered
    record = json.loads(rendered)["records"][-1]
    assert record["partial"] and record["result"]["next_cursor"] == "next"
    assert record["result"]["content"].startswith("</history>")
    offset = 0
    chunks = []
    while True:
        page = context.recall(1, offset)
        assert len(page) <= 5000
        header, chunk = page.split("\n", 1)
        chunks.append(chunk)
        offset = header.split("next_offset=")[1]
        if offset == "end":
            break
        offset = int(offset)
    assert json.loads("".join(chunks))["result"] == document


def test_edit_and_errors_survive_catalogue_churn():
    context = Context(max_chars=6000)
    context.add("block_card", {"card_id": "$CARD_1"}, {"status": "blocked"})
    context.add("get_cards", {}, "Error: unavailable")
    for i in range(150):
        context.add("list_tools", {"page": i}, {"items": [{"name": "data" * 800}]})
    rendered = context.render()
    records = json.loads(rendered)["records"]
    assert len(rendered) <= 6000
    assert records[0]["result"]["status"] == "blocked"
    assert records[1]["result"] == "Error: unavailable"
    assert records[-1]["index"] == 152
    assert len(records) < 152
    assert json.loads(context.recall(3).split("\n", 1)[1])["args"]["page"] == 0


def test_large_result_page_keeps_ids_and_cursor():
    context = Context()
    rows = [{"name": "a" * 4000, "id": f"$ITEM_{i}", "status": "pending"} for i in range(50)]
    context.add("get_items", {}, {"items": rows, "next_cursor": "cursor"})
    page = json.loads(context.render())["records"][-1]["result"]
    assert page["next_cursor"] == "cursor"
    assert [row["id"] for row in page["items"]] == [row["id"] for row in rows]


@pytest.mark.parametrize(
    ("index", "offset"), [(0, 0), (-1, 0), (1, -1), (1, 1000), (2, 0), (True, 0)]
)
def test_invalid_recall(index, offset):
    context = Context()
    context.add("noop", {}, None)
    with pytest.raises(ValueError):
        context.recall(index, offset)


def test_summary_keeps_business_facts_through_search_and_latest_passage():
    context = Context()
    context.add("get_products", {}, {"id": "$PRODUCT_1"})
    context.add("ask_client", {}, {"status": "answered", "data": {"option": "mobile"}})
    for i in range(50):
        context.add("corpus_command", {"query": i}, {"content": "a" * 900})
    context.add("file_read", {}, {"content": "b" * 13000})
    snapshot = context.snapshot()
    assert snapshot["count"] == 53
    records = snapshot["records"]
    assert [item["index"] for item in records[:2]] == [1, 2]
    assert records[-1]["result"]["content"] == "b" * 13000
    assert len(records) < 53
