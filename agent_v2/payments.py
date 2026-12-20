"""Compare observed payment executions with supplier accounts supplied by the caller."""

from decimal import Decimal, InvalidOperation
from typing import Any

Obj = dict[str, Any]
ACCOUNT_QUESTION = "utility_payment_accounts"


def _balance(payment: Obj, links: list[Obj]) -> str | None:
    """Conditional arithmetic only. A link does not prove that a credit is a refund."""
    posted = [row for row in links if row.get("status") == "posted"]
    if not posted or payment.get("status") != "posted":
        return None
    if any(row.get("currency") != payment.get("currency") for row in posted):
        return None
    try:
        amounts = [Decimal(str(row.get("amount"))) for row in [payment, *posted]]
    except InvalidOperation:
        return None
    if any(
        not n.is_finite() or n <= 0 or n > 10**18 or n.as_tuple().exponent < -2 for n in amounts
    ):
        return None
    remaining = amounts[0] - sum(amounts[1:])
    return f"{remaining:.2f}" if remaining >= 0 else None


class PaymentEvidence:
    """Only keep sanitized bank rows, keyed by their episode-local aliases."""

    def __init__(self) -> None:
        self.rows: dict[str, Obj] = {}
        self.wrong: str | None = None
        self.correct: str | None = None
        self.latest = 0
        self.asked = False
        self.reminded = False

    def observe(self, system: str, tool: str, result: Any, index: int) -> None:
        if (system, tool) == ("support", "ask_client") and isinstance(result, dict):
            if result.get("request_type") != ACCOUNT_QUESTION:
                return
            self.latest = index
            self.asked = True
            self.wrong = self.correct = None
            data = result.get("data")
            if result.get("status") == "answered" and isinstance(data, dict):
                wrong, correct = data.get("wrong_account"), data.get("correct_account")
                if (
                    all(isinstance(v, str) and v.strip() for v in (wrong, correct))
                    and wrong != correct
                ):
                    self.wrong, self.correct = wrong, correct
            return
        if system != "payments" or tool not in {"get_transactions", "get_transaction_details"}:
            return
        items = result.get("items", [result]) if isinstance(result, dict) else result
        if not isinstance(items, list):
            return
        for row in items:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                continue
            if row.get("execution_account") or row.get("original_transaction_id"):
                self.rows[row["id"]] = row
                self.latest = index
            elif (
                "execution_account" in row
                and "original_transaction_id" in row
                and self.rows.pop(row["id"], None) is not None
            ):
                self.latest = index

    def guidance(self, available: bool) -> Obj:
        if not self.wrong:
            if self.asked:
                return {"hint": "Недостаточно подтверждённых реквизитов. Избегай догадок."}
            if not available or not any(row.get("execution_account") for row in self.rows.values()):
                return {}
            return {
                "hint": (
                    "Если ошибка в лицевом счёте поставщика, запроси лицевые счета "
                    "через support.ask_client, используя указанный request. "
                    "transaction_selection уточняет дату или чек покупки."
                ),
                "request": {"type": ACCOUNT_QUESTION},
            }
        candidates = []
        for tid, row in self.rows.items():
            if row.get("execution_account") != self.wrong or row.get("original_transaction_id"):
                continue
            links = [r for r in self.rows.values() if r.get("original_transaction_id") == tid]
            candidate = {
                "transaction_id": tid,
                **{k: row.get(k) for k in ("execution_payee", "date", "amount", "status")},
                "linked": [{k: r.get(k) for k in ("id", "status", "amount")} for r in links[:8]],
            }
            if len(links) > 8:
                candidate["more_links"] = len(links) - 8
            elif (amount := _balance(row, links)) is not None:
                candidate["remaining_if_posted_links_are_refunds"] = amount
            candidates.append(candidate)
        return {
            "wrong_account_matches": candidates[:8],
            "match_count": len(candidates),
            "hint": (
                "Для каждой записи execution_account равен wrong_account из ответа клиента. "
                "Сверь получателя, период, детали исполнения и полноту выписки. "
                "Сверь регламент. Расчёт остатка применим, только если все связанные "
                "операции posted подтверждены как возвраты. Исключи processing из вычетов. "
                "Совпадение не означает согласие."
            ),
        }

    def check_accounts(self, args: Obj) -> None:
        if not self.wrong:
            return
        if args.get("utility_wrong_account") not in (None, self.wrong) or args.get(
            "utility_correct_account"
        ) not in (None, self.correct):
            raise ValueError(
                "Supplier accounts differ from the client's answer. Check both fields."
            )

    def before_case(self, args: Obj) -> str:
        if self.reminded or not (
            args.get("utility_wrong_account") or args.get("utility_correct_account")
        ):
            return ""
        self.reminded = True
        return (
            "Обращение пока не отправлено. Сверь счета по ответу клиента, исходные "
            "transaction_ids и остаток после зачтённых возвратов по payment_evidence. "
            "Исправь расхождения или повтори вызов, если всё проверено."
        )
