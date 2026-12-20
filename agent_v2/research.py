"""Task-local evidence about retrieval progress, never a tool restriction."""

import time
from collections import deque
from typing import Any

from .documents import header


class Research:
    def __init__(self, rules: dict):
        self.recent: deque[bool] = deque(maxlen=5)
        self.revisions: set[tuple[str, str]] = set()
        self.hits: set[tuple[str, int, str]] = set()
        self.pages: set[tuple[int, int]] = set()
        self.last_search: dict[str, int] = {}
        self.max_turns = rules.get("max_turns", 150)
        seconds = str(rules.get("run_timeout", "")).removesuffix("s")
        self.deadline = time.monotonic() + int(seconds) if seconds.isdecimal() else None

    def documents(self, result: Any) -> None:
        if not isinstance(result, dict) or not isinstance(result.get("items"), list):
            return
        count = len(self.revisions)
        for item in result["items"]:
            if not isinstance(item, dict):
                continue
            doc, rev = item.get("document_id"), item.get("revision_id")
            if isinstance(doc, str) and doc and isinstance(rev, str) and rev:
                self.revisions.add((doc, rev))
        self.recent.append(len(self.revisions) > count)

    def metadata(self, lines: dict[int, str]) -> None:
        if fields := header(lines):
            self.revisions.add((fields["document_id"], fields["revision_id"]))

    def check_revision(self, args: dict) -> None:
        doc, rev = args.get("document_id"), args.get("revision_id")
        if not (isinstance(doc, str) and isinstance(rev, str) and (doc, rev) in self.revisions):
            raise ValueError("Use document_id and revision_id from one knowledge result")

    def search(self, result: Any, index: int) -> None:
        if not isinstance(result, dict) or not isinstance(result.get("matches"), list):
            return
        seen = len(self.hits)
        # Never combine snippets across paths or separate responses.
        pages: dict[str, dict[int, str]] = {}
        conflicts: set[str] = set()
        for hit in result["matches"]:
            if not isinstance(hit, dict) or not (
                isinstance(hit.get("path"), str)
                and type(hit.get("line")) is int
                and isinstance(hit.get("text"), str)
            ):
                return
            path, line, text = hit["path"], hit["line"], hit["text"]
            self.hits.add((path, line, text))
            if path and 1 <= line <= 40:
                page = pages.setdefault(path, {})
                if page.setdefault(line, text) != text:
                    conflicts.add(path)
        for path, page in pages.items():
            if path not in conflicts:
                self.metadata(page)
        fresh = len(self.hits) - seen
        self.last_search = {"index": index, "matches": len(result["matches"]), "new_matches": fresh}
        self.recent.append(bool(fresh))

    def recall(self, index: int, offset: int = 0) -> None:
        self.recent.append((index, offset) not in self.pages)
        self.pages.add((index, offset))

    def reset(self) -> None:
        """After a business operation, prior material may be relevant again."""
        self.recent.clear()
        self.last_search = {}

    def seconds_left(self) -> float:
        return self.deadline - time.monotonic() if self.deadline is not None else float("inf")

    def guidance(self, index: int) -> dict:
        state = {}
        if self.recent.count(False) >= 3:
            state["search_review"] = (
                "Поиск и повторные чтения почти не добавляют фактов. Проверь по обращению "
                "уже найденные основания. Запрашивай только недостающий факт или новый "
                "диапазон строк. Если данных хватает, переходи к следующему шагу."
            )
            if self.last_search:
                state["last_search"] = self.last_search
        if self.max_turns - index <= 10 or self.seconds_left() <= 75:
            state["time_review"] = (
                "Осталось мало времени или ходов. Учти все просьбы клиента. "
                "Сохрани время на ответ и завершение. Учитывай доступ и согласие."
            )
        return state
