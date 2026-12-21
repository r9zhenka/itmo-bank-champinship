"""OpenAI Train endpoints with a shared local spending ledger.

Run from the repository root with
python -m a2a_agent --agent agent_v3.train:HoldTrainAgent --host 127.0.0.1 --port 8315
"""

import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from bank_agent import LUNA, LUNA_MAX_TOKENS, TERRA, BankAgent, ModelError, verify_route

LEDGER = Path("runs/v3-cost.sqlite")
LIMIT = 20_000_000  # microdollars, includes pending requests
STOP = 18_000_000  # leave margin for billing discrepancies


# Conservative microdollars per input and output token, including cache writes.
RESERVE_RATES = {LUNA: (0.50, 2), TERRA: (5, 20)}


def reserve(path, size, model=LUNA):
    # One token per wire byte, framing allowance and maximum output.
    input_rate, output_rate = RESERVE_RATES[model]
    amount = math.ceil((size + 8192) * input_rate + output_rate * LUNA_MAX_TOKENS)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS calls (reserve INTEGER, paid INTEGER, halt INTEGER)")
        total, halt = db.execute(
            "SELECT coalesce(sum(coalesce(paid,reserve)),0), max(halt) FROM calls"
        ).fetchone()
        if halt or total + amount > min(STOP, LIMIT):
            raise ModelError("Shared V3 spending limit or route stop", retry=False)
        rid = db.execute("INSERT INTO calls VALUES (?,NULL,0)", (amount,)).lastrowid
    return rid, amount


def settle(path, ticket, response, model=LUNA):
    rid, amount = ticket
    paid = None
    halt = True
    try:
        usage = response.get("usage") or {}
        cost = (usage.get("cost_details") or {}).get("upstream_inference_cost")
        fee = usage.get("cost")
        if not all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (cost, fee)):
            raise ModelError("Missing BYOK billing", retry=False)
        paid = math.ceil((cost + fee) * 1_000_000)
        verify_route(model, response)
        if not 0 < paid <= amount:
            raise ModelError("Unexpected cost on OpenAI route", retry=False)
        halt = False
    finally:
        with closing(sqlite3.connect(path, timeout=15)) as db, db:
            db.execute("UPDATE calls SET paid=?, halt=? WHERE rowid=?", (paid or None, halt, rid))


def billed_request(send, body, model=LUNA):
    ticket = reserve(LEDGER, len(body), model)
    # A timeout leaves the entire reservation in place, even if the caller retries.
    response = send(body)
    settle(LEDGER, ticket, response, model)
    return response


class TrainAgent(BankAgent):
    version = "3.9.0"
    train_variant = "v3.9"
    train_model = LUNA

    def __init__(self):
        os.environ["BANK_LUNA_EFFORT"] = "high"
        super().__init__(model=self.train_model, variant=self.train_variant)

    def request(self, body):
        return billed_request(super().request, body, self.model)


class ReviewTrainAgent(TrainAgent):
    version = "3.14.0-b"
    train_variant = "v3.14b"


class HoldTrainAgent(TrainAgent):
    version = "3.15.0-b"
    train_variant = "v3.15b"


class EvidenceTrainAgent(TrainAgent):
    version = "3.16.0"
    train_variant = "v3.16"


class DirectoryTrainAgent(TrainAgent):
    version = "3.17.0"
    train_variant = "v3.17"


class ConsentTrainAgent(TrainAgent):
    version = "3.18.0"
    train_variant = "v3.18"


class TerraTrainAgent(ConsentTrainAgent):
    train_model = TERRA
