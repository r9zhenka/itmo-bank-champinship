"""Bounded excerpts from bank procedures. They are evidence, never permissions."""

import re
from typing import Any

Obj = dict[str, Any]

_CHECK = re.compile(
    r"\b(?:проверьте|проверить|получите|получить|изучите|изучить|сверьте|сверить|"
    r"уточните|сопоставьте|убедитесь|подтвердите|необходимо|обязательно|"
    r"до оформления|перед оформлением|перед ответом|проверяется|требуется)\b",
    re.I,
)
_READ = re.compile(r"\b[a-z][a-z0-9_]*\.(?:get|list|check|read)_[a-z0-9_]+\b")


class Procedure:
    def __init__(self):
        self.excerpts: dict[tuple[str, str], Obj] = {}
        self.versions: dict[str, str] = {}
        self.latest = 0
        self.missing: dict[str, int] = {}

    def invalidate(self, path: str) -> None:
        self.excerpts = {k: v for k, v in self.excerpts.items() if k[0] != path}
        self.versions.pop(path, None)

    def document(self, result: Obj, index: int) -> None:
        """Only extract contiguous text actually returned by knowledge.file_read."""
        path = result["path"]
        version = result["sha256"]
        if self.versions.get(path) != version:
            self.invalidate(path)
            self.versions[path] = version
        self.latest = index
        for block in re.split(r"\n\s*\n|\n(?=#)", result["content"]):
            text = " ".join(block.split())
            match = _CHECK.search(text) or _READ.search(text)
            if not match:
                continue
            start = max(0, match.start() - 80)
            excerpt = text[start : start + 380]
            key = path, excerpt
            self.excerpts.pop(key, None)
            self.excerpts[key] = {"index": index, "excerpt": excerpt}
            if len(self.excerpts) > 3:
                self.excerpts.pop(next(iter(self.excerpts)))

    def observe_read(self, system: str, tool: str, result: Any, index: int) -> None:
        if system in ("support", "identity", "knowledge") or not tool.startswith(
            ("get_", "list_", "read_")
        ):
            return
        key = f"{system}.{tool}"
        error = result.get("error") or result.get("code") if isinstance(result, dict) else result
        if isinstance(result, (str, dict)) and "ERR_NOT_FOUND" in str(error):
            self.missing[key] = index
        elif result is not None and not (
            (isinstance(result, str) and result.startswith(("Error:", "ERR_")))
            or (isinstance(result, dict) and result.get("error"))
        ):
            self.missing.pop(key, None)

    def before_decision(self, system: str, tool: str, args: Obj, reads: dict[str, int]) -> bool:
        if not self.excerpts or system in {"knowledge", "identity"}:
            return False
        request = args.get("request")
        consent = (
            tool == "ask_client"
            and isinstance(request, dict)
            and str(request.get("type", "")).endswith("_confirmation")
        )
        change = tool.startswith(
            ("set_", "change_", "create_", "extend_", "issue_", "send_support_")
        )
        return (consent or change) and bool(self.review(reads)["unseen_reads"])

    def review(self, reads: dict[str, int]) -> Obj:
        if not self.excerpts:
            return {}
        excerpts = list(self.excerpts.values())
        named = {name for item in excerpts for name in _READ.findall(item["excerpt"])}
        return {
            "excerpts": excerpts,
            "reads": dict(list(reads.items())[-10:]),
            "unseen_reads": sorted(named - reads.keys())[:6],
            "hint": (
                "Сопоставь условия процедуры и уже полученные факты по нужному объекту. "
                "Выполни только применимые проверки. Упоминание операции не даёт полномочий."
            ),
        }
