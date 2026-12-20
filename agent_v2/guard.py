"""Task-local aliases and preflight checks for operations requested by the model."""

import json
import re
from collections import Counter, deque
from typing import Any

Obj = dict[str, Any]
PUBLIC = {
    ("support", "done"),
    ("servicing", "list_tariffs"),
    ("core_banking", "get_bank_date"),
    ("core_banking", "calculate"),
    *(
        ("knowledge", t)
        for t in (
            "file_read",
            "file_list",
            "file_search",
            "read_document",
            "search_documents",
            "corpus_command",
        )
    ),
}
PROTECTED_REFS = {
    "account",
    "card",
    "transaction",
    "loan",
    "deposit",
    "case",
    "subscription",
    "autopayment",
    "confirmation",
    "penalty",
    "document",
    "request",
}
SECRET_FIELDS = {"credential", "answer_id", "otp", "cvv", "code_word", "full_number", "birth_date"}


def entity_type(name: str) -> str:
    name = name.removeprefix("get_").removesuffix("_details")
    if name.endswith("request"):
        return "request"
    if name.endswith("_case"):
        return "case"
    return {
        "penalties": "penalty",
        "transactions": "transaction",
        "operations": "transaction",
        "transaction_selection": "selection",
        "block_card": "card",
        "release_hold": "transaction",
        "unblock_operation": "transaction",
    }.get(name, name.removesuffix("s"))


def limit_conflict(args: Obj, request: Obj, current: Obj | None = None) -> bool:
    """Distinct channels or periods may be independent even on the same product."""
    target = args.get("card_id") or args.get("account_id") or args.get("object_id")
    if request.get("object_id") != target:
        return False
    product = "card" if args.get("card_id") else "account" if args.get("account_id") else None
    if (
        product
        and request.get("object_type") in {"card", "account"}
        and product != request["object_type"]
    ):
        return False
    kind = args.get("limit_type")
    channel = {
        "daily_cash_withdrawal": "cash",
        "sbp": "sbp",
        "internet_operations": "internet_operations",
    }.get(kind)
    if channel:
        if request.get("request_type") == "credit_limit":
            return False
        if (
            request.get("channel") in {"cash", "sbp", "internet_operations"}
            and channel != request["channel"]
        ):
            return False
    period = args.get("period")
    if not period and channel == "cash":
        period = "daily"
    if not period and channel == "sbp":
        period = (current or {}).get("sbp_limit_period")
    return not (period and request.get("period") and period != request["period"])


class Entities:
    def __init__(self) -> None:
        self.customer: str | None = None
        self.aliases: dict[str, str] = {}
        self.ids: dict[str, str] = {}
        self.kinds: dict[str, set[str]] = {}
        self.counts: Counter[str] = Counter()
        self.cards: dict[str, Obj] = {}
        self.last4: str | None = None
        self.confirmations: dict[str, Obj] = {}
        self.orders: dict[str, str] = {}
        self.receipt: str | None = None
        self.pending_limits: dict[str, Obj] = {}
        self.limits: dict[str, Obj] = {}

    def bind(self, kind: str, value: str) -> str:
        self.kinds.setdefault(value, set()).add(kind)
        if value not in self.ids:
            label = re.sub("[^A-Z0-9_]", "_", kind.upper())
            self.counts[label] += 1
            alias = "$" + label + "_" + str(self.counts[label])
            self.ids[value] = alias
            self.aliases[alias] = value
        return self.ids[value]

    def observe(self, tool: str, result: Any) -> Any:
        """Only learn IDs from bank replies, never model-generated arguments."""
        if isinstance(result, dict):
            if result.get("customer_id") not in (None, self.customer):
                return {"error": "Different customer. Do not use this record."}
            if tool == "ask_client":
                data = result.get("data") or {}
                if isinstance(data, dict) and data.get("customer_id") in (None, self.customer):
                    if result.get("request_type") == "card_last4":
                        self.last4 = None
                        if result.get("status") == "answered":
                            digits = str(data.get("last4", ""))
                            choices = set(
                                re.findall(r"(?<!\d)[0-9]{4}(?!\d)", str(result.get("text", "")))
                            )
                            if digits:
                                choices.add(digits)
                            if len(choices) == 1:
                                candidate = choices.pop()
                                if re.fullmatch("[0-9]{4}", candidate):
                                    self.last4 = candidate
                                    result = {**result, "data": {**data, "last4": candidate}}
                    if result.get("confirmation_id") and (
                        result.get("status") == "confirmed" or data.get("confirmed") is True
                    ):
                        self.confirmations[result["confirmation_id"]] = data
        if tool in {"get_transactions", "get_transaction_details", "get_operations"}:
            rows = result.get("items", [result]) if isinstance(result, dict) else result
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict) or row.get("customer_id") not in (None, self.customer):
                    continue
                tid, order = row.get("id"), row.get("order_id")
                if isinstance(tid, str) and tid and isinstance(order, str) and order:
                    self.orders[tid] = order
        if tool == "get_limits" and isinstance(result, dict):
            target = result.get("card_id") or result.get("account_id")
            if isinstance(target, str):
                self.limits[target] = result
        if tool in {"get_limit_request", "get_limit_requests"}:
            rows = result.get("items", [result]) if isinstance(result, dict) else result
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict) or row.get("customer_id") not in (None, self.customer):
                    continue
                request, target = row.get("id"), row.get("object_id")
                if not isinstance(request, str) or not isinstance(target, str):
                    continue
                if row.get("requires_decision") is True and row.get("status") == "pending":
                    self.pending_limits[request] = row
                elif row.get("status") in {"approved", "declined", "cancelled", "completed"}:
                    self.pending_limits.pop(request, None)
        if tool == "get_cards":
            cards = result.get("items", []) if isinstance(result, dict) else result
            if isinstance(cards, list):
                self.cards = {
                    card["id"]: card
                    for card in cards
                    if isinstance(card, dict)
                    and card.get("id")
                    and card.get("customer_id") in (None, self.customer)
                }
        if tool == "ask_client" and isinstance(result, dict):
            kind = entity_type(result.get("request_type") or tool)
            if result.get("request_type") == "transaction_selection":
                data = result.get("data")
                self.receipt = None
                if (
                    result.get("status") == "answered"
                    and isinstance(data, dict)
                    and data.get("customer_id") in (None, self.customer)
                ):
                    receipt = data.get("receipt")
                    if isinstance(receipt, str) and receipt:
                        self.receipt = receipt
            return self._view(result, kind)
        return self._view(result, entity_type(tool))

    def receipt_matches(self) -> list[str]:
        """Exact cross-references for inspection only. Never infer consent or select an ID."""
        return [
            self.ids[tid]
            for tid, order in self.orders.items()
            if order == self.receipt and tid in self.ids
        ]

    def _view(self, data: Any, kind: str) -> Any:
        if isinstance(data, list):
            return [self._view(item, kind) for item in data]
        if not isinstance(data, dict):
            return data
        if data.get("customer_id") not in (None, self.customer):
            return {"error": "Different customer"}
        view = {}
        for key, value in data.items():
            if key in SECRET_FIELDS:
                continue
            if isinstance(value, str) and value:
                if value == self.customer:
                    value = "$CURRENT_CUSTOMER"
                elif kind == "selection" and key == "receipt" and value in self.ids:
                    value = self.ids[value]
                elif key == "id" or key.endswith("_id"):
                    name = kind if key == "id" else key[:-3]
                    value = self.bind(name, value)
            if isinstance(value, (list, dict)):
                child = kind if key in {"items", "data", "records"} else entity_type(key)
                value = self._view(value, child)
            view[key] = value
        return view

    def resolve(self, data: Any, field: str = "") -> Any:
        if isinstance(data, dict):
            return {k: self.resolve(v, k) for k, v in data.items()}
        if isinstance(data, list):
            return [self.resolve(v, field.removesuffix("s")) for v in data]
        if field == "customer_id":
            if not self.customer or data not in (self.customer, "$CURRENT_CUSTOMER"):
                raise ValueError("Customer mismatch")
            return self.customer
        if not isinstance(data, str):
            return data
        if field == "text":
            return re.sub(r"\$CASE_\d+\b", lambda m: self.aliases.get(m[0], m[0]), data)
        if re.fullmatch(r"\$[A-Z][A-Z0-9_]*", data):
            if data not in self.aliases:
                raise ValueError("Unknown alias. Read the corresponding bank object first.")
            data = self.aliases[data]
        if (
            field.endswith("_id")
            and field[:-3] in PROTECTED_REFS
            and field[:-3] not in self.kinds.get(data, set())
        ):
            if field == "transaction_id" and "selection" in self.kinds.get(data, set()):
                raise ValueError(
                    "Client selection ID is not a bank transaction ID. "
                    "Compare receipt, order_id and the bank records."
                )
            raise ValueError(f"Unobserved {field}. Read the relevant bank object first.")
        return data

    def render_pending_requests(self, text: str) -> str:
        """Render only references to pending applications with a verified owner."""

        def number(match: re.Match) -> str:
            request = self.aliases.get(match[0])
            if (
                not request
                or not self.customer
                or (self.pending_limits.get(request, {}).get("customer_id") != self.customer)
            ):
                raise ValueError("Use a verified pending request reference or omit its number.")
            return request

        return re.sub(r"\$REQUEST_\d+\b", number, text)

    def guard(self, tool: str, args: Obj) -> None:
        if tool == "set_limit" and any(
            limit_conflict(args, request, self.limits.get(request["object_id"]))
            for request in self.pending_limits.values()
        ):
            raise ValueError("Pending limit request requires a decision. Check its workflow first.")
        if tool == "block_card":
            card = self.cards.get(args.get("card_id"))
            if not card or card.get("status") == "blocked":
                raise ValueError("Read cards first. Never block an already blocked card.")
            if len(self.cards) > 1 or self.last4 is not None:
                matches = [c for c in self.cards.values() if str(c.get("last4")) == self.last4]
                if matches != [card]:
                    raise ValueError("Select a unique card via support.ask_client(card_last4).")
        if "confirmation_id" in args:
            proof = self.confirmations.get(args["confirmation_id"])
            if proof is None or any(
                proof[k] != v
                for k, v in args.items()
                if k in proof and (k.endswith("_id") or k in ("amount", "currency"))
            ):
                raise ValueError("Missing or mismatched client confirmation")


class RepeatedReadError(ValueError):
    """The same read is already available in this task's recent history."""


class LoopGuard:
    """Refuse repeated writes even after a timeout. Reads may repeat after progress."""

    def __init__(self) -> None:
        self.recent: deque[str] = deque(maxlen=10)
        self.business_reads: Counter[str] = Counter()
        self.writes: set[str] = set()
        self.cases: set[tuple[str, str, str]] = set()

    @staticmethod
    def _targets(system: str, args: Obj) -> set[tuple[str, str, str]]:
        transactions = set(args.get("transaction_ids") or [])
        if args.get("transaction_id"):
            transactions.add(args["transaction_id"])
        return {(system, args.get("category", ""), t) for t in transactions}

    def invalid_arguments(self, system: str, tool: str, args: Obj) -> None:
        # The exact rejected payload stays blocked. Only a corrected case can proceed.
        if tool == "create_case":
            self.cases.difference_update(self._targets(system, args))

    def check(self, system: str, tool: str, args: Obj) -> bool:
        """Return whether a business read repeats since the last change."""
        read = (
            system == "directory"
            or (system, tool) in PUBLIC
            or tool.startswith(("get_", "list_", "search_", "read_", "find_", "check_"))
            or tool == "ask_client"
            or args.get("operation") == "read"
        )
        scope = args
        if not read:
            scope = {k: v for k, v in scope.items() if k not in {"confirmation_id", "answer_id"}}
        key = json.dumps([system, tool, scope], sort_keys=True, ensure_ascii=False)
        if not read:
            if key in self.writes:
                raise ValueError("Duplicate write. Reconcile status instead of retrying.")
            if tool == "create_case":
                targets = self._targets(system, args)
                if self.cases.intersection(targets):
                    raise ValueError("Duplicate case. Inspect the existing case instead.")
                self.cases.update(targets)
            self.writes.add(key)
            self.recent.clear()
            self.business_reads.clear()
        elif system not in {"directory", "knowledge"} and tool != "ask_client":
            # Directory pages and unrelated lookups must not evict earlier business reads.
            if self.business_reads[key] >= 2:
                raise RepeatedReadError("Read loop. Already checked twice since the last change.")
            self.business_reads[key] += 1
            return self.business_reads[key] > 1
        elif self.recent.count(key) >= 2:
            raise RepeatedReadError("Read loop. Use an earlier result, change approach or finish.")
        self.recent.append(key)
        return False
