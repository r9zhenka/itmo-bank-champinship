"""One-shot checks for premature completion. No actions or permissions are inferred."""

from typing import Any

Obj = dict[str, Any]


class Review:
    def __init__(self) -> None:
        self.last: dict[str, int] = {}
        self.pending_selection = False
        self.declined = False
        self.changed = False
        self.reviewed: set[str] = set()

    def observe(self, system: str, tool: str, result: Any, index: int) -> None:
        if system == "knowledge":
            return
        key = f"{system}.{tool}"
        self.last.pop(key, None)
        self.last[key] = index
        if isinstance(result, str) and result.startswith(
            ("Error:", "UNKNOWN_", "INVALID_", "Ошибка")
        ):
            return
        if isinstance(result, dict) and result.get("error"):
            return
        if key == "support.ask_client":
            if isinstance(result, dict):
                status = result.get("status")
                if str(result.get("request_type")).endswith("_selection"):
                    self.pending_selection = status == "unknown"
                if status in ("declined", "refused"):
                    self.declined = True
            return
        if tool.startswith(("get_", "list_", "search_", "find_", "read_", "check_")):
            return
        self.changed = True

    def hint(self, system: str, tool: str, args: Obj) -> str:
        if tool == "create_case" and not any(
            v and k != "customer_id" and k.endswith(("_id", "_ids")) for k, v in args.items()
        ):
            category = "case"
            issue = (
                "Проверь, предусмотрена ли профильная операция и нужно ли связать обращение "
                "с конкретным объектом. Проверь обязательные уведомления."  # noqa: RUF001
            )
        elif system == "support" and tool in ("done", "send_support_message"):
            category = "finish"
            if self.declined:
                return ""
            if self.pending_selection:
                issue = (
                    "Клиент не выбрал объект. Статус unknown не означает отказ. "
                    "Проверь доступные варианты и уточни по фактам, если это возможно."
                )
            elif not self.changed:
                issue = (
                    "Сверь каждую просьбу клиента с полученными данными. Достаточно ли "  # noqa: RUF001
                    "оснований для ответа? Если клиент просил действие или выдачу документа, "
                    "проверь, выполнено ли это либо объяснён ли обоснованный отказ. "
                    "При справочном вопросе ничего не меняй."
                )
            else:
                return ""
        else:
            return ""
        if category in self.reviewed:
            return ""
        self.reviewed.add(category)
        return (
            "Действие пока не отправлено. "
            + issue
            + " Если всё учтено, повтори предложенный вызов. Проверка однократная."
        )

    def references(self) -> dict[str, int]:
        return dict(list(self.last.items())[-15:])
