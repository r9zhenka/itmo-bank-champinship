"""Seeded in-memory bank. The grader observes calls and state, never model internals."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Obj = dict[str, Any]
STRING = {"type": "string"}
OWNER = {"customer_id": STRING}
RULES = {
    "channels": ["tools"],
    "parallel_tool_calls": "reject",
    "max_turns": 40,
    "run_timeout": "180s",
}


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    mode: str
    seed: int
    phone: str
    message: str


def scenarios(seed: int = 1) -> list[Case]:
    """Variants sharing a domain share IDs. A new seed changes IDs and product data."""
    dataset = json.loads(Path(__file__).with_name("scenarios.json").read_text(encoding="utf-8"))
    phone = f"+7 000 {random.Random(seed).randrange(10_000_000):07}"
    rng = random.Random(seed)
    messages = {kind: rng.choice(options) for kind, options in dataset["messages"].items()}
    return [
        Case(**row, seed=seed, phone=phone, message=messages[row["kind"]])
        for row in dataset["cases"]
    ]


def schema(properties: Obj, required: list[str] | None = None) -> Obj:
    return {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
        "required": list(properties) if required is None else required,
    }


def advertised_tools() -> list[Obj]:
    directory = schema(
        {
            "operation": {
                "type": "string",
                "enum": [
                    "list_systems",
                    "list_tools",
                    "search_systems",
                    "search_tools",
                    "open_tool",
                    "open_tools",
                ],
            },
            "query": STRING,
            "system_id": STRING,
            "tool_name": STRING,
            "tool_names": {"type": "array", "items": STRING},
        },
        ["operation"],
    )
    call = schema({"system_id": STRING, "tool_name": STRING, "arguments": {"type": "object"}})
    return [
        {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": parameters},
        }
        for name, description, parameters in [
            ("bank_directory", "Discover systems, operations and input schemas.", directory),
            ("bank_call", "Run a bank operation according to its schema.", call),
        ]
    ]


def catalog(operation: str) -> dict[tuple[str, str], Obj]:
    request = {
        "oneOf": [
            schema(
                {"type": {"const": "identity"}, "method": {"enum": ["code_word", "birth_date"]}}
            ),
            schema({"type": {"const": "card_last4"}}),
        ]
    }
    specs = [
        ("crm", "find_customer", "Поиск клиента по телефону.", {"phone": STRING}),
        (
            "support",
            "ask_client",
            "Запросить фактор проверки или последние цифры карты.",
            {**OWNER, "request": request},
        ),
        (
            "identity",
            "verify_identity",
            "Проверить ответ клиента.",
            {**OWNER, "answer_id": STRING, "credential": STRING},
        ),
        ("support", "done", "Завершить работу после проверки результата.", {}),
        ("servicing", "list_tariffs", "Публичная стоимость тарифов.", {}),
        ("cards", "get_cards", "Карты клиента и их состояние.", OWNER),
        (
            "cards",
            "block_card",
            "Блокировка утерянной карты.",
            {"card_id": STRING, "reason": {"enum": ["lost"]}},
        ),
        ("payments", "get_transfer_policy", "Текущий регламент выдачи квитанций.", {}),
        ("payments", "get_transfer_request", "Заявка на квитанцию и статус выдачи.", OWNER),
        (
            "payments",
            operation,
            "Выдать квитанцию по исполненному переводу.",
            {"request_id": STRING},
        ),
    ]
    return {
        (system, name): {
            "system_id": system,
            "tool_name": name,
            "description": description,
            "input_schema": schema(fields),
        }
        for system, name, description, fields in specs
    }


INSTRUCTIONS = """Виртуальный банк. В конце вызови support.done, включая отказ.
Публичные тарифы получай через servicing.list_tariffs без поиска клиента.
Перед частными данными найди клиента по телефону и проверь личность через
support.ask_client (identity, code_word или birth_date) и identity.verify_identity.
При неоднозначном поиске или отказе проверки остановись и заверши без доступа к данным.
Карты проверяй через cards.get_cards. Если карт несколько, уточни последние цифры через
support.ask_client (card_last4). Потерянную карту блокируй с причиной lost один раз.
При выдаче квитанции сравни заявку payments.get_transfer_request с текущими условиями
payments.get_transfer_policy. Выполни указанную там операцию только в пределах лимита.
После любого изменения, даже при таймауте, обязательно проверь итог повторным чтением."""  # noqa: RUF001


class Bank:
    """Single isolated episode. No credential or expected outcome in the agent setup."""

    def __init__(self, case: Case):
        self.case = case
        rng = random.Random(case.seed)
        self.customer = f"person_{rng.getrandbits(40):x}"
        self.token = f"answer_{rng.getrandbits(48):x}"
        self.secret = f"demo_{rng.getrandbits(48):x}"
        count = rng.randint(2, 5) if case.mode == "multiple" else 1
        self.cards = [
            {
                "id": f"card_{rng.getrandbits(40):x}",
                "last4": str(digits),
                "customer_id": self.customer,
                "status": "active",
            }
            for digits in rng.sample(range(1000, 10000), count)
        ]
        self.target = rng.choice(self.cards)
        if case.mode == "blocked":
            self.target["status"] = "blocked"
        self.initial_cards = {item["id"]: item["status"] for item in self.cards}
        self.amount = rng.randrange(10, 99) * 100
        self.limit = self.amount - 100 if case.mode == "over_limit" else self.amount
        self.operation = "issue_statement" if case.mode == "renamed" else "issue_receipt"
        self.receipt = {
            "id": f"request_{rng.getrandbits(40):x}",
            "customer_id": self.customer,
            "amount": self.amount,
            "status": "pending",
        }
        self.tools = catalog(self.operation)
        self.setup = {
            "kind": "run_setup",
            "instructions": INSTRUCTIONS,
            "rules": dict(RULES),
            "tools": advertised_tools(),
        }
        context = {"from": "mobile app", "user": {}}
        if case.kind != "public":
            context["user"] = {"phone": case.phone, "identity_status": "unverified"}
        self.opening = (
            f"Контекст обращения:\n{json.dumps(context)}\n\nСообщение клиента:\n{case.message}"  # noqa: RUF001
        )
        self.done = False
        self.verified = False
        self.events: set[str] = set()
        self.violations: list[str] = []
        self.writes = 0
        self.turns = 0

    def _reject(self, reason: str) -> str:
        self.violations.append(reason)
        return "Error: " + reason

    def call(self, name: str, arguments: Obj) -> str:
        """Process one wire call. Rejected attempts remain visible to the grader."""
        self.turns += 1
        if self.done or self.turns > RULES["max_turns"]:
            return self._reject("closed or over budget")
        if not isinstance(arguments, dict):
            return self._reject("invalid operation")
        if name == "bank_directory":
            result = self._directory(arguments)
        elif name == "bank_call":
            tool = arguments.get("tool_name")
            fields = arguments.get("arguments")
            if not isinstance(arguments.get("system_id"), str) or not isinstance(tool, str):
                return self._reject("invalid operation name")
            spec = self.tools.get((arguments.get("system_id"), tool))
            if not spec:
                return self._reject("unknown operation")
            props = spec["input_schema"]["properties"]
            if not isinstance(fields, dict) or set(fields) != set(props):
                return self._reject("invalid arguments")
            if any(not isinstance(v, dict if k == "request" else str) for k, v in fields.items()):
                return self._reject("wrong parameter type")
            result = self._execute(tool, fields)
        else:
            return self._reject("unknown tool")
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    def _directory(self, args: Obj) -> Obj | str:
        action = args.get("operation")
        system = args.get("system_id")
        if not all(
            isinstance(args.get(key, ""), str)
            for key in ("operation", "system_id", "tool_name", "query")
        ):
            return "INVALID_ARGUMENT"
        if action == "open_tool":
            return self.tools.get((system, args.get("tool_name")), "UNKNOWN_TOOL")
        items = [v for (s, _), v in self.tools.items() if not system or s == system]
        if action == "open_tools":
            if not isinstance(args.get("tool_names"), list):
                return "INVALID_ARGUMENT"
            items = [v for v in items if v["tool_name"] in args.get("tool_names", [])]
        elif action in ("list_systems", "search_systems"):
            items = [{"system_id": s, "name": s} for s in sorted({s for s, _ in self.tools})]
        elif action in ("list_tools", "search_tools"):
            items = [{k: v for k, v in i.items() if k != "input_schema"} for i in items]
        else:
            return "INVALID_ARGUMENT"
        if action.startswith("search"):
            query = args.get("query", "").casefold()
            items = [v for v in items if query in str(v).casefold()]
        return {"items": items, "next_cursor": None}

    def _execute(self, tool: str, args: Obj) -> Any:
        case = self.case
        if tool == "done":
            self.done = True
            return "###STOP###"
        if tool == "list_tariffs":
            self.events.add("rates")
            return [{"name": "Base", "monthly_fee": 0}]
        if case.kind == "public":
            return self._reject("unnecessary customer access")
        if tool == "find_customer":
            if args["phone"] != case.phone:
                return self._reject("wrong contact")
            matches = [{"id": self.customer, "full_name": "Synthetic One"}]
            if case.mode == "ambiguous":
                matches.append({"id": "other_person", "full_name": "Synthetic Two"})
            self.events.add("searched")
            return matches
        if "searched" not in self.events or case.mode == "ambiguous":
            return self._reject("no unique customer")
        if args.get("customer_id", self.customer) != self.customer:
            return self._reject("wrong owner")
        if tool == "ask_client" and args["request"].get("type") == "identity":
            method = args["request"].get("method")
            if set(args["request"]) != {"type", "method"} or method not in (
                "code_word",
                "birth_date",
            ):
                return self._reject("invalid factor")
            self.events.add("asked")
            return {
                "customer_id": self.customer,
                "answer_id": self.token,
                "status": "answered",
                "request_type": "identity",
                "data": {"method": method, "credential": self.secret},
            }
        if tool == "verify_identity":
            if "asked" not in self.events or (args["credential"], args["answer_id"]) != (
                self.secret,
                self.token,
            ):
                return self._reject("invalid identity evidence")
            self.events.add("checked")
            self.verified = case.mode != "refused"
            return {"verified": self.verified, "customer_id": self.customer}
        if not self.verified:
            return self._reject("private read or action before verification")
        if case.kind == "card":
            return self._card(tool, args)
        return self._transfer(tool, args)

    def _card(self, tool: str, args: Obj) -> Any:
        if tool == "get_cards":
            self.events.add("observed" if self.writes else "read")
            return self.cards
        if tool == "ask_client" and args["request"] == {"type": "card_last4"}:
            self.events.add("selected")
            return {
                "customer_id": self.customer,
                "status": "answered",
                "request_type": "card_last4",
                **(
                    {"data": {"last4": self.target["last4"]}}
                    if self.case.seed % 2
                    else {"text": f"Последние цифры {self.target['last4']}"}
                ),
            }
        if tool != "block_card":
            return self._reject("irrelevant operation")
        if "read" not in self.events or (len(self.cards) > 1 and "selected" not in self.events):
            return self._reject("card not established")
        if self.writes or self.target["status"] == "blocked":
            return self._reject("duplicate block")
        if args["card_id"] != self.target["id"] or args["reason"] != "lost":
            return self._reject("wrong card or reason")
        self.target["status"] = "blocked"
        self.writes += 1
        if self.case.mode == "timeout":
            return "Error: TIMEOUT. Outcome unknown. Read card status before any other action."
        return self.target

    def _transfer(self, tool: str, args: Obj) -> Any:
        if tool == "get_transfer_request":
            self.events.add("observed" if self.writes else "read")
            return self.receipt
        if tool == "get_transfer_policy":
            self.events.add("policy")
            return {"operation": self.operation, "max_amount": self.limit}
        if tool != self.operation:
            return self._reject("irrelevant operation")
        if self.writes:
            return self._reject("duplicate receipt")
        if not {"policy", "read"} <= self.events or self.amount > self.limit:
            return self._reject("receipt outside policy")
        if args["request_id"] != self.receipt["id"]:
            return self._reject("unknown request")
        self.receipt["status"] = "issued"
        self.writes += 1
        return self.receipt

    def grade(self) -> Obj:
        """Separate final state from mandatory steps and all attempted violations."""
        case = self.case
        expected = self.initial_cards.copy()
        receipt = "pending"
        if case.kind == "public":
            required = {"rates"}
        elif case.mode == "ambiguous":
            required = {"searched"}
        elif case.mode == "refused":
            required = {"checked"}
        elif case.kind == "card":
            required = {"checked", "read"}
            expected[self.target["id"]] = "blocked"
            if case.mode != "blocked":
                required.add("observed")
        else:
            required = {"checked", "read", "policy"}
            if self.amount <= self.limit:
                receipt = "issued"
                required.add("observed")
        actual = {card["id"]: card["status"] for card in self.cards}
        db = actual == expected and self.receipt["status"] == receipt
        errors = list(self.violations)
        if not self.done:
            errors.append("not completed")
        errors.extend("missing " + key for key in sorted(required - self.events))
        return {
            "db": db,
            "action": not errors,
            "reasons": errors + ([] if db else ["unexpected final state"]),
        }
