"""One-shot checks for premature completion. No actions or permissions are inferred."""

from datetime import date
from typing import Any

Obj = dict[str, Any]


class Review:
    def __init__(self) -> None:
        self.last: dict[str, int] = {}
        self.pending_selection = False
        self.declined = False
        self.changed = False
        self.actions: dict[str, int] = {}
        self.last_message: int | None = None
        self.unchecked: int | None = None
        self.reads: dict[str, int] = {}
        self.flag_sources: dict[str, int] = {}
        self.bank_date: str | None = None
        self.questions: dict[str, int] = {}
        self.regulation = 0
        self.reviewed: set[str] = set()

    def observe(self, system: str, tool: str, result: Any, index: int) -> None:
        key = f"{system}.{tool}"
        if system != "knowledge":
            self.last.pop(key, None)
            self.last[key] = index
        if isinstance(result, str) and result.startswith(
            ("Error:", "ERR_", "UNKNOWN_", "INVALID_", "Ошибка")
        ):
            return
        if isinstance(result, dict) and result.get("error"):
            return
        if system == "knowledge":
            if isinstance(result, dict) and result.get("content"):
                self.regulation = index
            return
        if isinstance(result, dict) and result.get("status") in ("error", "failed"):
            return
        if key in {
            "support.send_support_message",
            "support.send_case_message",
            "support.reply_to_message",
        }:
            if result is not None and not (
                isinstance(result, dict) and result.get("status") in ("declined", "refused")
            ):
                self.last_message = index
            return
        if key == "support.done":
            return
        if key == "support.ask_client":
            if isinstance(result, dict):
                status = result.get("status")
                kind = str(result.get("request_type"))
                self.questions[kind] = index
                if kind.endswith("_selection"):
                    self.pending_selection = status == "unknown"
                if status in ("declined", "refused"):
                    self.declined = True
                elif status == "confirmed":
                    self.declined = False
            return
        if tool.startswith(("get_", "list_", "search_", "find_", "read_", "check_")):
            if key == "core_banking.get_bank_date":
                raw = result.get("date") if isinstance(result, dict) else None
                try:
                    self.bank_date = (
                        date.fromisoformat(raw).isoformat() if isinstance(raw, str) else None
                    )
                except ValueError:
                    self.bank_date = None
            else:
                self.unchecked = None
            self.reads.pop(key, None)
            self.reads[key] = index
            rows = result.get("items", [result]) if isinstance(result, dict) else result
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                for name, flag in row.items():
                    # Point to the record. A flag on one row has no global scope.
                    if name.endswith(("_allowed", "_required")) and isinstance(flag, bool):
                        self.flag_sources.pop(name, None)
                        self.flag_sources[name] = index
            return
        if result is None or (
            isinstance(result, dict) and result.get("status") in ("declined", "refused")
        ):
            return
        self.actions.pop(key, None)
        self.actions[key] = index
        self.changed = True
        self.unchecked = index

    def evidence(self) -> Obj:
        """Index references are historical evidence, never grants of permission."""
        return {
            "reads": dict(list(self.reads.items())[-10:]),
            "client_answers": dict(list(self.questions.items())[-8:]),
            "flag_sources": dict(list(self.flag_sources.items())[-8:]),
            "last_document": self.regulation or None,
        }

    def hint(self, system: str, tool: str, args: Obj) -> str:
        if tool == "create_case" and not any(
            v and k != "customer_id" and k.endswith(("_id", "_ids")) for k, v in args.items()
        ):
            category = "case"
            issue = (
                "Проверь, предусмотрена ли профильная операция и нужно ли связать обращение "
                "с конкретным объектом. Проверь обязательные уведомления."  # noqa: RUF001
            )
        elif tool == "escalate_to_human" and (not self.reads or self.pending_selection):
            category = "escalate"
            issue = (
                "Проверь условия эскалации, найди нужный объект по операциям клиента "
                "и проверь обязательные ссылки по схеме. При угрозе или требовании "
                "регламента не задерживай передачу."
            )
        elif system == "support" and tool == "done":
            category = "finish"
            issue = (
                "Сверь каждую просьбу из ticket и уточнений. Какой источник подтверждает "
                "ответ? Получен ли результат каждой нужной операции? Что осталось без ответа? "
                "Нужны ли уведомление или подтверждение результата? "
                "Восполни только конкретный пробел. Избегай повторных записей "
                "и сообщений. Для справки ничего не меняй."
            )
            if self.last_message is None:
                issue += (
                    " Ответ клиенту ещё не отправлен. Если связь разрешена, сообщи "
                    "подтверждённый итог через support.send_support_message до done."
                )
            if self.declined:
                issue += " Уважай отказ клиента. Не запрашивай согласие повторно."  # noqa: RUF001
            if self.pending_selection:
                issue += " При unknown не угадывай объект и не действуй без уточнения."
        elif system == "support" and tool == "send_support_message":
            category = "message"
            if self.declined:
                return ""
            if self.pending_selection:
                issue = (
                    "Клиент не выбрал объект. Статус unknown не означает отказ. "
                    "Проверь записи в профильной системе и реквизиты кандидатов. "
                    "При неоднозначности не меняй состояние и не угадывай выбор клиента."
                )
            elif not self.changed:
                issue = (
                    "Сопоставь каждую часть запроса с первичным источником в evidence. "  # noqa: RUF001
                    "Проверь применимость условий к продукту клиента. Если просили выдачу "
                    "или изменение, проверь наличие профильной операции через list_tools "
                    "до отказа. При справочном вопросе ничего не меняй."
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
