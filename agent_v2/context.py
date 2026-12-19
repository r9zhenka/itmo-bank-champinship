"""Per-task evidence store. The model sees bounded, untrusted JSON data."""

import json
from dataclasses import dataclass
from typing import Any

_PRIORITY = (
    "next_cursor",
    "status",
    "error",
    "code",
    "id",
    "customer_id",
    "card_id",
    "transaction_id",
    "case_id",
    "confirmation_id",
    "path",
    "start_line",
    "end_line",
    "total_lines",
    "total",
    "offset",
    "truncated",
    "complete",
    "last4",
    "amount",
    "date",
    "currency",
    "merchant",
    "name",
    "profile_label",
    "tool_name",
    "system_id",
    "required",
    "request_type",
    "requires_decision",
    "matches",
    "sources",
    "content",
)


def _json(value: Any) -> str:
    # Keep document markup and fences inside the data boundary in the prompt.
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", r"\u003c").replace(">", r"\u003e").replace("`", r"\u0060")


def _group_matches(result: Any) -> Any:
    """Group repeated excerpts, retaining each path, line and other match attributes."""
    if not isinstance(result, dict) or not isinstance(result.get("matches"), list):
        return result
    groups: dict[str, list[dict]] = {}
    for hit in result["matches"]:
        if not isinstance(hit, dict) or not isinstance(hit.get("text"), str):
            return result
        groups.setdefault(hit["text"], []).append({k: v for k, v in hit.items() if k != "text"})
    if len(groups) == len(result["matches"]):
        return result
    matches = [{"text": text, "sources": sources} for text, sources in groups.items()]
    return {**result, "matches": matches}


def _preview(value: Any, limit: int) -> Any:
    """Keep whole values when possible. For large tables give each row a share."""
    if len(_json(value)) <= limit:
        return value
    if isinstance(value, str):
        # Count JSON escapes (line breaks, quotes, etc.) in the fitted prefix.
        low, high = 0, min(len(value), limit)
        while low < high:
            middle = (low + high + 1) // 2
            if len(_json(value[:middle] + "…")) <= limit:
                low = middle
            else:
                high = middle - 1
        return value[:low] + "…"
    if isinstance(value, list):
        items = []
        left = limit - 2
        for i, row in enumerate(value):
            if left < 24:
                break
            share = max(180, left // (len(value) - i))
            item = _preview(row, min(left, share))
            left -= len(_json(item)) + 1
            if left < 0:
                break
            items.append(item)
        return items
    if isinstance(value, dict):
        fields = {}
        left = limit - 2
        keys = [key for key in _PRIORITY if key in value]
        keys += [key for key in value if key.endswith("_id") and key not in keys]
        keys += [key for key in value if key not in _PRIORITY and not key.endswith("_id")]
        for key in keys:
            budget = left - len(_json(key)) - 2
            if budget < 4:
                continue
            part = _preview(value[key], budget)
            if (key in {"id", "next_cursor"} or key.endswith("_id")) and part != value[key]:
                continue
            remaining = budget - len(_json(part))
            if remaining >= 0:
                fields[key] = part
                left = remaining
        return fields
    return value


@dataclass(frozen=True)
class _Record:
    raw: str
    brief: str
    long: str
    important: bool


class Context:
    """Store local snapshots and render recent evidence plus durable decisions."""

    def __init__(self, max_chars: int = 26_000):
        if max_chars < 128:
            raise ValueError("Context needs at least 128 characters")
        self.max_chars = max_chars
        self._records: list[_Record] = []

    def add(self, tool: str, args: dict, result: Any) -> None:
        index = len(self._records) + 1
        header = {"index": index, "tool": tool}
        raw = _json({**header, "args": args, "result": result})
        view = raw
        if tool == "file_search":
            grouped = _group_matches(result)
            candidate = _json({**header, "args": args, "result": grouped})
            if len(candidate) < len(raw):
                view, result = candidate, grouped

        def fit(limit: int) -> str:
            if len(view) <= limit:
                return view
            item = {**header, "partial": True, "args": _preview(args, limit // 4)}
            budget = limit - len(_json({**item, "result": None}))
            if budget > 8:
                item["result"] = _preview(result, budget)
            if len(_json(item)) > limit:
                item.pop("args")
            if len(_json(item)) > limit:
                item.pop("result", None)
            if len(_json(item)) > limit:
                item.pop("tool")
            return _json(item)

        # Preserve changes, client responses and diagnostics ahead of catalogue noise.
        read = tool.startswith(("get_", "file_", "read_", "list_", "open_tool", "search_"))
        error = isinstance(result, str) or (isinstance(result, dict) and "error" in result)
        cap = max(self.max_chars - 64, 64)
        brief = fit(min(400, cap))
        long = fit(min(cap, max(500, self.max_chars * 3 // 5)))
        self._records.append(_Record(raw, brief, long, error or not read))

    def changes(self, since: int) -> dict:
        """Evidence since the last model request, without rewriting earlier messages."""
        return {
            "count": len(self._records),
            "records": [json.loads(r.long) for r in self._records[since:]],
        }

    def render(self, *, limit: int | None = None) -> str:
        """Reserve space for the latest result. Emit selected records in original order."""
        count = len(self._records)
        prefix = '{"count":' + str(count) + ',"records":['
        remaining = min(limit or self.max_chars, self.max_chars) - len(prefix) - 2
        chosen: dict[int, str] = {}
        if count:
            last = self._records[-1]
            chosen[count - 1] = last.long if len(last.long) <= remaining else last.brief
            remaining -= len(chosen[count - 1])

        order = sorted(
            range(count - 1),
            key=lambda i: (i >= count - 4, self._records[i].important, i),
            reverse=True,
        )
        for i in order:
            text = self._records[i].brief
            if len(text) + 1 <= remaining:
                chosen[i] = text
                remaining -= len(text) + 1
        for i in sorted(chosen, reverse=True):
            text = self._records[i].long
            extra = len(text) - len(chosen[i])
            if 0 < extra <= remaining:
                chosen[i] = text
                remaining -= extra
        return prefix + ",".join(chosen[i] for i in sorted(chosen)) + "]}"

    def recall(self, index: int, offset: int = 0) -> str:
        """Page through the original record, including omitted entries and full argument values."""
        if type(index) is not int or not 1 <= index <= len(self._records):
            raise ValueError("Unknown history index (starts at 1)")
        text = self._records[index - 1].raw
        if type(offset) is not int or not 0 <= offset < len(text):
            raise ValueError("Invalid history offset (starts at 0)")
        end = offset + 4900
        next_offset = end if end < len(text) else "end"
        return f"record={index} offset={offset} next_offset={next_offset}\n{text[offset:end]}"
