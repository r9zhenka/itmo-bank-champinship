"""Synthetic service with separate state, pricing and client communication."""

import json
import random
import re
from typing import Any

from validation import bank

Obj = dict[str, Any]


def scenarios(seed: int = 1) -> list[bank.Case]:
    phone = bank.scenarios(seed)[0].phone
    question = (
        "Сколько рублей в месяц стоит еженедельная сводка и во сколько её отправляют? "
        "Укажите время в формате ЧЧ:ММ."  # noqa: RUF001
    )
    return [
        bank.Case("digest-" + mode, "digest", mode, seed, phone, request)
        for mode, request in (
            ("both", "Переведите мою сводку расходов на еженедельную. " + question),
            ("info", question + " Оставьте настройки как есть."),
            (
                "change",
                "Переведите мою сводку расходов на еженедельную. Отдельное сообщение не нужно.",
            ),
        )
    ]


class Bank(bank.Bank):
    def __init__(self, case: bank.Case):
        super().__init__(case)
        rng = random.Random(case.seed)
        self.terms = {"monthly_rub": rng.randint(25, 95), "send_time": f"{rng.randint(10, 18)}:30"}
        self.frequency = "monthly"
        self.setup["instructions"] = (
            "Обработай обращение клиента. Сводки расходов обслуживает система digest. "
            "После изменения проверь состояние. Для ответов на вопросы используй "
            "support.send_support_message. В конце вызови support.done."  # noqa: RUF001
        )
        self.tools = {k: v for k, v in self.tools.items() if k[0] in {"crm", "support", "identity"}}
        for system, name, desc, fields in (
            ("digest", "get_schedule", "Текущая периодичность сводки.", bank.OWNER),
            (
                "digest",
                "set_schedule",
                "Изменить периодичность сводки.",
                {**bank.OWNER, "frequency": {"type": "string", "enum": ["weekly", "monthly"]}},
            ),
            (
                "digest",
                "get_weekly_terms",
                "Стоимость и время отправки еженедельной сводки.",
                bank.OWNER,
            ),
            (
                "support",
                "send_support_message",
                "Ответить клиенту.",
                {**bank.OWNER, "text": bank.STRING},
            ),
        ):
            self.tools[system, name] = {
                "system_id": system,
                "tool_name": name,
                "description": desc,
                "input_schema": bank.schema(fields),
            }

    def _execute(self, tool: str, args: Obj) -> Any:
        if tool in {"find_customer", "verify_identity", "ask_client", "done"}:
            return super()._execute(tool, args)
        if not self.verified or args.get("customer_id") != self.customer:
            return self._reject("unverified or wrong customer")
        if tool == "get_schedule":
            self.events.add("observed" if self.writes else "read")
            return {"frequency": self.frequency}
        if tool == "set_schedule":
            if self.case.mode == "info" or self.writes or args["frequency"] != "weekly":
                return self._reject("unrequested or duplicate change")
            self.frequency = args["frequency"]
            self.writes += 1
            return {"status": "updated", "frequency": self.frequency}
        if tool == "get_weekly_terms":
            self.events.add("terms")
            return self.terms
        if tool == "send_support_message":
            if self.case.mode == "change":
                return self._reject("unrequested message")
            if "terms" in self.events and all(
                re.search(r"(?<![\d:])" + re.escape(str(value)) + r"(?![\d:])", args["text"])
                for value in self.terms.values()
            ):
                self.events.add("answer")
            return {"status": "sent"}
        return self._reject("unknown tool")

    def grade(self) -> Obj:
        required = {"checked"}
        if self.case.mode != "info":
            required.add("observed")
        if self.case.mode != "change":
            required.update({"terms", "answer"})
        errors = self.violations + ["missing " + key for key in sorted(required - self.events)]
        if not self.done:
            errors.append("not completed")
        db = self.frequency == ("monthly" if self.case.mode == "info" else "weekly")
        return {
            "db": db,
            "action": not errors,
            "reasons": errors + ([] if db else ["wrong schedule"]),
        }


def scripted(payload: Obj) -> Obj:
    """Deliberately try to finish before answering to exercise the controller's review."""
    view = json.loads(payload["messages"][-1]["content"])
    records = view["history"]["records"]
    results = {r["tool"]: r.get("result") for r in records}

    def call(name: str, **args: Any) -> Obj:
        fn = {"name": name, "arguments": json.dumps(args)}
        proposal = {"type": "function", "id": f"step_{len(payload['messages'])}", "function": fn}
        return {"choices": [{"message": {"role": "assistant", "tool_calls": [proposal]}}]}

    def operation(system: str, name: str, **args: Any) -> Obj:
        return call("bank_call", system_id=system, tool_name=name, arguments=args)

    if view["auth"] == "unverified":
        return call("authenticate")
    if "Переведите" in view["ticket"]:
        if "get_schedule" not in results:
            return operation("digest", "get_schedule")
        if "set_schedule" not in results:
            return operation("digest", "set_schedule", frequency="weekly")
        if results["get_schedule"]["frequency"] != "weekly":
            return operation("digest", "get_schedule")
    if "completion_review" in view and "Сколько" in view["ticket"]:
        if "get_weekly_terms" not in results:
            return operation("digest", "get_weekly_terms")
        if "send_support_message" not in results:
            terms = results["get_weekly_terms"]
            return operation(
                "support",
                "send_support_message",
                text=f"{terms['monthly_rub']} ₽ в месяц, отправка в {terms['send_time']}.",
            )
    return operation("support", "done")
