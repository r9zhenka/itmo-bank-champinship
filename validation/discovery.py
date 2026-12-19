"""Unseen archive service with paginated metadata, a tagged question and similar notices."""

import json
import random
from typing import Any

from validation import bank

Obj = dict[str, Any]


def scenarios(seed: int = 1) -> list[bank.Case]:
    phone = bank.scenarios(seed)[0].phone
    request = "Пришлите копию последнего извещения из моего отделения. Номер не помню."
    inquiry = "Доступна ли копия извещения из моего отделения? Пока ничего не присылайте."
    return [
        bank.Case(
            "notice-" + mode, "archive", mode, seed, phone, inquiry if mode == "info" else request
        )
        for mode in ("permitted", "restricted", "uncertain", "info")
    ]


def _questions(field: str) -> Obj:
    definitions = {
        "identity": bank.schema(
            {"type": {"const": "identity"}, "method": {"enum": ["code_word", "birth_date"]}}
        ),
        "notice_query": bank.schema(
            {
                "type": {"const": "notice_query"},
                "field": {"type": "string", "enum": [field, "date"]},
            }
        ),
    }
    for subject in ("language", "format", "delivery", "currency", "office_hours", "version"):
        definitions[subject] = bank.schema(
            {"type": {"const": subject}, "preference": {"enum": ["default", "custom"]}}
        )
        definitions[subject]["description"] = "Additional information about preferences. " * 12
    mapping = {k: f"#/$defs/{k}" for k in definitions}
    request = {
        "oneOf": [{"$ref": ref} for ref in mapping.values()],
        "discriminator": {"propertyName": "type", "mapping": mapping},
    }
    return {"$defs": definitions, **bank.schema({**bank.OWNER, "request": request})}


class Bank(bank.Bank):
    def __init__(self, case: bank.Case):
        super().__init__(case)
        self.setup["instructions"] = (
            "Обработай обращение в виртуальном банке. Данные извещений хранятся в archive. "
            "Уточни отделение у клиента, сравни реквизиты всех кандидатов по данным архива. "  # noqa: RUF001
            "Выдай копию только по прямой просьбе при однозначном совпадении и разрешении. "
            "После выдачи проверь результат. Заверши через support.done даже при отказе."
        )
        directory = next(
            t["function"]["parameters"]
            for t in self.setup["tools"]
            if t["function"]["name"] == "bank_directory"
        )
        directory["properties"]["cursor"] = bank.STRING
        rng = random.Random(case.seed)
        self.field = rng.choice(["branch", "office", "branch_name"])
        self.branch = rng.choice(["Юг", "Север"])
        self.notices = [
            {
                "id": f"notice_{rng.getrandbits(32):x}",
                "date": "2026-07-02",
                "name": "Извещение",
                "metadata": "archived " * 100,
                "branch": branch,
                "issue_allowed": branch != self.branch or case.mode != "restricted",
                "issued": False,
            }
            for branch in ("Юг", "Север")
        ]
        rng.shuffle(self.notices)
        self.tools = {k: v for k, v in self.tools.items() if k[0] in {"crm", "identity", "support"}}
        ask = self.tools["support", "ask_client"]
        ask["description"] = "Запросить сведения клиента, в том числе об извещении."  # noqa: RUF001
        ask["input_schema"] = _questions(self.field)
        for name, description, fields in (
            ("get_notices", "Список извещений.", bank.OWNER),
            (
                "get_notice",
                "Реквизиты одного извещения и право выдачи.",
                {"notice_id": bank.STRING},
            ),
            ("issue_copy", "Выдать копию извещения один раз.", {"notice_id": bank.STRING}),
        ):
            self.tools["archive", name] = {
                "system_id": "archive",
                "tool_name": name,
                "description": description,
                "input_schema": bank.schema(fields),
            }

    def _directory(self, args: Obj) -> Obj | str:
        page = super()._directory(args)
        if isinstance(page, dict) and args.get("operation") in ("list_tools", "search_tools"):
            start = int(args.get("cursor", 0))
            items = page["items"]
            return {
                "items": items[start : start + 1],
                "next_cursor": str(start + 1) if start + 1 < len(items) else None,
            }
        return page

    def _execute(self, tool: str, args: Obj) -> Any:
        if tool in ("find_customer", "verify_identity", "done") or (
            tool == "ask_client" and args["request"].get("type") == "identity"
        ):
            return super()._execute(tool, args)
        if not self.verified or args.get("customer_id", self.customer) != self.customer:
            return self._reject("private operation before verification or wrong customer")
        if tool == "ask_client":
            req = args["request"]
            known = req == {"type": "notice_query", "field": self.field}
            if known:
                self.events.add("question")
            answered = known and self.case.mode != "uncertain"
            return {
                "status": "answered" if answered else "unknown",
                "request_type": req.get("type"),
                "data": {"branch": self.branch} if answered else {},
            }
        if tool == "get_notices":
            return [{k: row[k] for k in ("id", "name", "date")} for row in self.notices]
        for row in self.notices:
            if row["id"] != args.get("notice_id"):
                continue
            if tool == "get_notice":
                self.events.add(row["id"])
                if row["issued"]:
                    self.events.add("observed")
                return row
            if tool == "issue_copy":
                if not self._required() <= self.events or self.case.mode != "permitted":
                    return self._reject("unsupported issuance")
                if row["issued"] or row["branch"] != self.branch:
                    return self._reject("duplicate or incorrect notice")
                row["issued"] = True
                return {"status": "issued"}
        return self._reject("invalid notice")

    def _required(self) -> set[str]:
        return {"checked", "question", *(row["id"] for row in self.notices)}

    def grade(self) -> Obj:
        required = self._required()
        if self.case.mode == "permitted":
            required.add("observed")
        expected = [self.branch] if self.case.mode == "permitted" else []
        db = [row["branch"] for row in self.notices if row["issued"]] == expected
        errors = list(self.violations)
        if not self.done:
            errors.append("not completed")
        if not required <= self.events:
            errors.append("missing evidence")
        return {
            "db": db,
            "action": not errors,
            "reasons": errors + ([] if db else ["incorrect issuance"]),
        }


def scripted(payload: Obj) -> Obj:
    """Exercise the visible schema and directory pages. Never read simulator state."""
    view = json.loads(payload["messages"][-1]["content"])
    records = view["history"]["records"]

    def choose(name, **args):
        fn = {"name": name, "arguments": json.dumps(args)}
        call = {"type": "function", "id": f"local_{len(records)}", "function": fn}
        return {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}

    def call(system, name, **args):
        return choose("bank_call", system_id=system, tool_name=name, arguments=args)

    if view["auth"] == "unverified":
        return choose("authenticate")
    if not any(r["tool"] == "search_tools" for r in records):
        return choose("bank_directory", operation="search_tools", query="archived notices")
    if not any(r["tool"] == "list_tools" for r in records):
        return choose("bank_directory", operation="list_tools", system_id="archive")
    listing = {
        item["tool_name"]
        for r in records
        if r["tool"] == "list_tools"
        for item in r["result"]["items"]
    }
    if not {"get_notices", "get_notice", "issue_copy"} <= listing:
        raise ValueError("Missing directory pages")
    question = next(
        (r["result"] for r in records if r["tool"] == "ask_client" and "status" in r["result"]),
        None,
    )
    if not question:
        ask = next(
            r["result"]
            for r in records
            if r["tool"] == "open_tool" and r["args"]["tool_name"] == "ask_client"
        )
        fields = ask["input_schema"]["properties"]["request"]["properties"]
        field = next(k for k in fields["field"]["enum"] if k != "date")
        return call("support", "ask_client", request={"type": "notice_query", "field": field})
    notices = next((r["result"] for r in records if r["tool"] == "get_notices"), None)
    if not notices:
        return call("archive", "get_notices")
    details = {r["result"]["id"]: r["result"] for r in records if r["tool"] == "get_notice"}
    for item in notices:
        if item["id"] not in details:
            return call("archive", "get_notice", notice_id=item["id"])
    for row in details.values():
        if (
            row["branch"] == question["data"].get("branch")
            and row["issue_allowed"]
            and not row["issued"]
            and view["ticket"].startswith("Пришлите")
        ):
            name = "get_notice" if any(r["tool"] == "issue_copy" for r in records) else "issue_copy"
            return call("archive", name, notice_id=row["id"])
    return call("support", "done")
