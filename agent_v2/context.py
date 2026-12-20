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
    "kind",
    "amount",
    "date",
    "merchant",
    "currency",
    "order_id",
    "receipt",
    "transaction_id",
    "card_id",
    "customer_id",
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


def _preview(value: Any, limit: int, facts: set[str] | None = None) -> Any:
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
            item = _preview(row, min(left, share), facts)
            left -= len(_json(item)) + 1
            if left < 0:
                break
            items.append(item)
        return items
    if isinstance(value, dict):
        fields = {}
        left = limit - 2
        keys = [key for key in _PRIORITY if key in value]
        flags = [k for k in value if k.endswith(("_allowed", "_required")) and k not in keys]
        keys[5:5] = flags
        if facts:
            # Keep comparable fields visible without choosing a match or inferring consent.
            matches = [k for k, v in value.items() if isinstance(v, str) and v in facts]
            keys = matches + [k for k in keys if k not in matches]
        keys += [key for key in value if key.endswith("_id") and key not in keys]
        keys += [key for key in value if key not in keys]
        for key in keys:
            budget = left - len(_json(key)) - 2
            if budget < 4:
                continue
            part = _preview(value[key], budget, facts)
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
    priority: int
    tool: str
    repeat_key: str | None


class Context:
    """Store local snapshots and render recent evidence plus durable decisions."""

    def __init__(self, max_chars: int = 26_000):
        if max_chars < 128:
            raise ValueError("Context needs at least 128 characters")
        self.max_chars = max_chars
        self._records: list[_Record] = []
        self._client_facts: set[str] = set()
        self._totals: dict[str, int] = {}
        self._documents: dict[str, tuple[str, dict[int, tuple[str, int]]]] = {}

    def __len__(self) -> int:
        return len(self._records)

    def remember_document(self, result: Any) -> int | None:
        """Return the number of new lines, or None when coverage is unknown."""
        if not isinstance(result, dict) or not isinstance(result.get("path"), str):
            return None
        path = result["path"]
        version = result.get("sha256")
        if not version or not isinstance(version, str):
            self._documents.pop(path, None)
            self._totals.pop(path, None)
            return None
        if path not in self._documents or self._documents[path][0] != version:
            self._documents[path] = (version, {})
            self._totals.pop(path, None)
        start, end = result.get("start_line"), result.get("end_line")
        content = result.get("content")
        if (
            type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end
            or not isinstance(content, str)
            or result.get("truncated")
        ):
            return None
        lines = content.splitlines(keepends=True)
        if len(lines) != end - start + 1:
            return None
        cache = self._documents[path][1]
        if any(
            n in cache and cache[n][0].rstrip("\r\n") != line.rstrip("\r\n")
            for n, line in enumerate(lines, start)
        ):
            # Inconsistent content under the same version must not be stitched together.
            cache.clear()
            self._totals.pop(path, None)
            return None
        total = result.get("total_lines")
        if type(total) is int and total >= end:
            self._totals[path] = total
        old = len(cache)
        cache.update((n, (line, len(self))) for n, line in enumerate(lines, start))
        return len(cache) - old

    def next_range(self, path: str, end: int) -> dict | None:
        """Suggest at most 32 adjacent unread lines, without crossing a known page."""
        total = self._totals.get(path)
        if total is None or end >= total:
            return None
        cache = self._documents[path][1]
        if end not in cache or end + 1 in cache:
            return None
        last = min(end + 32, total)
        for n in range(end + 2, last + 1):
            if n in cache:
                last = n - 1
                break
        return {"path": path, "start_line": end + 1, "end_line": last}

    def passage(self, args: dict) -> dict | None:
        if set(args) - {"path", "start_line", "end_line"}:
            return None
        path = args.get("path")
        start, end = args.get("start_line", 1), args.get("end_line")
        if not isinstance(path, str) or type(start) is not int or type(end) is not int:
            return None
        end = min(end, self._totals.get(path, end))
        if path not in self._documents or not 1 <= start <= end:
            return None
        version, cache = self._documents[path]
        if end - start + 1 > len(cache):
            return None
        lines = []
        sources = {}
        for n in range(start, end + 1):
            if n not in cache:
                return None
            line, index = cache[n]
            sources[index] = None
            lines.append(line if n == end or line.endswith(("\n", "\r")) else line + "\n")
        return {
            "source_index": next(iter(sources)),
            "source_indices": list(sources),
            "path": path,
            "sha256": version,
            "start_line": start,
            "end_line": end,
            "content": "".join(lines),
        }

    def add(self, tool: str, args: dict, result: Any, *, projection: dict | None = None) -> None:
        if tool == "ask_client" and isinstance(result, dict) and result.get("status") == "answered":
            data = result.get("data")
            if isinstance(data, dict):
                facts = {
                    v
                    for v in data.values()
                    if isinstance(v, str) and 3 <= len(v) <= 128 and v != "$CURRENT_CUSTOMER"
                }
                if facts - self._client_facts:
                    self._client_facts.update(facts)
                    # A client can clarify after the read. Update only future summaries.
                    for i, old in enumerate(self._records):
                        if old.priority >= 2 and old.tool.startswith(("get_", "read_", "list_")):
                            row = json.loads(old.raw)
                            self._records[i] = self._pack(
                                i + 1, old.tool, row["args"], row["result"], None
                            )
        self._records.append(self._pack(len(self._records) + 1, tool, args, result, projection))

    def _pack(
        self, index: int, tool: str, args: dict, result: Any, projection: dict | None
    ) -> _Record:
        header = {"index": index, "tool": tool}
        raw = _json({**header, "args": args, "result": result})
        view = raw
        if projection is not None:
            result = projection
            view = _json({**header, "partial": True, "args": args, "result": result})
        if tool in {"file_search", "corpus_command"}:
            grouped = _group_matches(result)
            candidate = _json({**header, "args": args, "result": grouped})
            if len(candidate) < len(raw):
                view, result = candidate, grouped

        read = tool.startswith(("get_", "read_", "list_"))

        def fit(limit: int) -> str:
            if len(view) <= limit:
                return view
            item = {**header, "partial": True, "args": _preview(args, limit // 4)}
            budget = limit - len(_json({**item, "result": None}))
            if budget > 8:
                item["result"] = _preview(result, budget, self._client_facts if read else None)
            if len(_json(item)) > limit:
                item.pop("args")
            if len(_json(item)) > limit:
                item.pop("result", None)
            if len(_json(item)) > limit:
                item.pop("tool")
            return _json(item)

        # Keep evidence from business systems ahead of superseded directory entries.
        search = tool.startswith(("file_", "open_tool", "search_")) or tool in {
            "corpus_command",
            "recall",
            "request_schema",
            "list_systems",
            "list_tools",
            "find_customer",
            "verify_identity",
        }
        error = (
            isinstance(result, str)
            and result.startswith(("Error:", "ERR_", "INVALID_", "UNKNOWN_"))
        ) or (isinstance(result, dict) and "error" in result)
        priority = 0 if search else 2 if read else 3
        unknown = (
            tool == "ask_client" and isinstance(result, dict) and result.get("status") == "unknown"
        )
        if (
            read
            and isinstance(result, dict)
            and any(isinstance(v, str) and v in self._client_facts for v in result.values())
        ):
            priority = 3
        if error or unknown:
            priority = 1
        # A repeated page or inconclusive selection must not displace other candidates.
        repeat_key = None
        if read or search or unknown:
            repeat_key = _json([tool, args, result])
        cap = max(self.max_chars - 64, 64)
        brief = fit(min(1400 if read and not search else 400, cap))
        long = fit(min(cap, max(500, self.max_chars * 3 // 5)))
        return _Record(raw, brief, long, priority, tool, repeat_key)

    def message_preview(self, index: int | None) -> dict | None:
        """Use only the planner's own outgoing text, never customer/identity arguments."""
        if index is None or not 1 <= index <= len(self._records):
            return None
        row = json.loads(self._records[index - 1].raw)
        if row["tool"] not in {"send_support_message", "send_case_message", "reply_to_message"}:
            return None
        text = row["args"].get("text")
        return {"index": index, "text": _preview(text, 700) if isinstance(text, str) else None}

    def changes(self, since: int) -> dict:
        """Evidence since the last model request, without rewriting earlier messages."""
        return {
            "count": len(self._records),
            "records": [json.loads(r.long) for r in self._records[since:]],
        }

    def snapshot(self) -> dict:
        """Leave room for new turns without truncating the latest result to a tiny preview."""
        latest = len(self._records[-1].long) if self._records else 0
        # Deduplication leaves room to append more stable message pairs between snapshots.
        budget = max(self.max_chars // 3, latest + self.max_chars // 5)
        return json.loads(self.render(limit=budget))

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

        latest = {r.tool: i for i, r in enumerate(self._records)}

        def rank(i: int) -> tuple:
            item = self._records[i]
            return (i >= count - 3, item.priority, latest[item.tool] == i, i)

        order = sorted(range(count - 1), key=rank, reverse=True)
        seen = {self._records[-1].repeat_key} if count else set()
        # Give small business records room for distinguishing fields before search snippets.
        # Reserve part of the budget for other reads even with many similar candidates.
        detail_budget = remaining * 3 // 5
        for i in order:
            item = self._records[i]
            if item.repeat_key is not None and item.repeat_key in seen:
                continue
            seen.add(item.repeat_key)
            text = item.brief
            extra = len(item.long) - len(text)
            if item.priority >= 2 and len(item.long) <= 3600 and 0 < extra <= detail_budget:
                text = item.long
                detail_budget -= extra
            if len(text) + 1 <= remaining:
                chosen[i] = text
                remaining -= len(text) + 1
        for i in sorted(chosen, key=rank, reverse=True):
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
