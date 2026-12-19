"""Local identity workflow. No factors or customer identifiers supplied by the planner."""

import json
import re
from typing import Any

from agent_v2.guard import Entities

Obj = dict[str, Any]
FIND = ("crm", "find_customer")
ASK = ("support", "ask_client")
VERIFY = ("identity", "verify_identity")


def contact(opening: str) -> tuple[Obj, str]:
    """Read a single leading platform context, never search free text for identifiers."""
    head, separator, tail = opening.partition("Сообщение клиента:")
    if not separator or not head.strip().startswith("Контекст обращения:"):
        return {}, opening
    raw = head.strip().removeprefix("Контекст обращения:").strip()
    try:
        value = json.loads(raw)
    except ValueError:
        return {}, opening
    if not isinstance(value, dict) or not isinstance(value.get("user"), dict):
        return {}, opening
    return value, tail.strip() if separator else opening


class Identity:
    def __init__(self, entities: Entities, context: Obj):
        self.entities = entities
        user = context.get("user", {})
        self.phone = user.get("phone")
        self.name: str | None = None
        self.method = "code_word"
        self.status = "unverified"
        self.reason = ""
        self.step: tuple[str, str] | None = None
        self.evidence: Obj = {}

    def fail(self, reason: str) -> None:
        self.status = "failed"
        self.reason = reason
        self.step = None
        self.evidence.clear()
        self.entities.customer = None

    def start(self, method: str) -> None:
        if self.status != "unverified" or self.step:
            raise ValueError("Identity flow already completed or in progress")
        if not isinstance(self.phone, str) or not self.phone.strip():
            self.fail("No trusted phone in ticket context")
            return
        if method not in ("code_word", "birth_date"):
            raise ValueError("Unsupported identity method")
        self.method = method
        self.step = FIND

    def arguments(self) -> Obj:
        if self.step == FIND:
            return {"phone": self.phone}
        if self.step == ASK:
            return {
                "customer_id": self.entities.customer,
                "request": {"type": "identity", "method": self.method},
            }
        if self.step == VERIFY:
            return {"customer_id": self.entities.customer, **self.evidence}
        raise ValueError("Identity not in progress")

    def receive(self, result: Any) -> None:
        if self.step == FIND:
            items = result.get("items") if isinstance(result, dict) else result
            if (
                isinstance(items, list)
                and len(items) == 1
                and isinstance(items[0], dict)
                and isinstance(items[0].get("id"), str)
                and items[0]["id"]
                and not (
                    isinstance(result, dict)
                    and (result.get("next_cursor") or result.get("total", 1) != 1)
                )
            ):
                self.entities.customer = items[0]["id"]
                self.name = items[0].get("full_name")
                self.step = ASK
            else:
                self.fail("No unique customer. Do not choose an arbitrary match.")
            return
        if self.step == ASK:
            row = result if isinstance(result, dict) else {}
            data = row.get("data")
            if (
                row.get("status") == "answered"
                and row.get("request_type") == "identity"
                and row.get("customer_id") == self.entities.customer
                and isinstance(data, dict)
                and data.get("method", self.method) == self.method
                and all(
                    isinstance(v, str) and v for v in (row.get("answer_id"), data.get("credential"))
                )
            ):
                self.evidence = {"answer_id": row["answer_id"], "credential": data["credential"]}
                self.step = VERIFY
            else:
                self.fail("Missing or mismatched factor from the current customer")
            return
        if self.step == VERIFY:
            self.evidence.clear()
            self.step = None
            ok = (
                isinstance(result, dict)
                and result.get("verified") is True
                and result.get("customer_id") == self.entities.customer
            )
            if isinstance(result, str):
                ok = bool(
                    re.fullmatch(r"Личность клиента [^\n.!?]+ подтверждена\.", result.strip())
                    and " не " not in result.lower()
                    and (
                        not self.name
                        or result.strip() == f"Личность клиента {self.name} подтверждена."
                    )
                )
            if ok:
                self.status = "verified"
            else:
                self.fail("Verification did not succeed")
