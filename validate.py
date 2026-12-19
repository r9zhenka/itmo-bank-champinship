"""Run synthetic tasks locally through the same A2A service used by the championship."""

import argparse
import json
import time
from threading import Event
from typing import Any

from a2a_agent import AgentService, TaskState, text_part
from bank_agent import LUNA, MODELS, BankAgent
from report_runs import read_stats
from validation import bank as standard
from validation import challenge, completion, discovery, policy
from validation.bank import Case


class ValidationAgent(BankAgent):
    """Wait for the asynchronous failure callback before the CLI reads the last log."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.exported = Event()

    def end(self, task: TaskState, reason: str) -> None:
        try:
            super().end(task, reason)
        finally:
            self.exported.set()


def episode(service: AgentService, case: Case) -> dict[str, Any]:
    if case.kind == "digest":
        bank = completion.Bank(case)
    elif case.kind == "archive":
        bank = discovery.Bank(case)
    elif case.kind in {"public", "card", "transfer"}:
        bank = standard.Bank(case)
    else:
        bank = challenge.Bank(case)
    task_id = None
    reason = "failed"

    def send(data: dict, text: str | None = None) -> dict:
        parts = [{"kind": "data", "data": data}]
        if text:
            parts.append(text_part(text))
        message = {"messageId": f"m{bank.turns}", "role": "user", "kind": "message", "parts": parts}
        if task_id:
            message["taskId"] = task_id
        return list(service.message_stream({"message": message}, None))[-1]

    start = time.monotonic()
    rules = bank.setup["rules"]
    event = send(bank.setup, bank.opening)
    task_id = event["taskId"]
    while event["status"]["state"] == "input-required":
        parts = event["status"]["message"]["parts"]
        calls = parts[0].get("data", {}).get("calls", [])
        if len(calls) != 1:
            bank.violations.append("expected exactly one tool call")
            service.tasks_cancel({"id": task_id})
            break
        call = calls[0]
        content = bank.call(call["name"], call["arguments"])
        results = [{"call_id": call["id"], "content": content}]
        data = {"kind": "tool_results", "results": results}
        if bank.done:
            reason = "done"
        elif bank.turns >= rules["max_turns"]:
            reason = "max_turns"
        elif time.monotonic() - start >= float(rules["run_timeout"].removesuffix("s")):
            reason = "run_timeout"
        else:
            event = send(data)
            continue
        # Match the platform: the final message carries both the result and the end signal.
        service.message_send(
            {
                "message": {
                    "taskId": task_id,
                    "messageId": "end",
                    "role": "user",
                    "kind": "message",
                    "parts": [
                        {"kind": "data", "data": data},
                        {"kind": "data", "data": {"kind": "run_end", "reason": reason}},
                    ],
                }
            },
            None,
        )
        break
    return {
        "task": task_id,
        "case": case.name,
        "seed": case.seed,
        "turns": bank.turns,
        "stop": reason,
        **bank.grade(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use paid OpenRouter inference")
    parser.add_argument("--model", choices=list(MODELS), help="OpenRouter model for --live")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=1, help="Number of successive seeds")
    suites = {
        "standard": standard,
        "challenge": challenge,
        "discovery": discovery,
        "completion": completion,
    }
    parser.add_argument("--suite", choices=suites, default="standard")
    parser.add_argument("--case", action="append")
    parser.add_argument(
        "--baseline", action="store_true", help="Test the original agent (live only)"
    )
    args = parser.parse_args()
    if args.count < 1 or (args.baseline and not args.live):
        parser.error("Use a positive count. Baseline requires --live.")
    if args.model and not args.live:
        parser.error("--model requires --live")
    scenarios = suites[args.suite].scenarios
    if args.case and set(args.case) - {c.name for c in scenarios()}:
        parser.error("Unknown case for this suite")

    def scripted(payload):
        if args.suite == "standard":
            return policy.scripted(payload)
        return suites[args.suite].scripted(policy.merged(payload))

    mode = "OpenRouter" if args.live else "offline scripted planner"
    agent = ValidationAgent(
        simulate=None if args.live else scripted,
        demo=True,
        baseline=args.baseline,
        model=args.model,
    )
    if args.live:
        print(f"Model: {agent.model}", flush=True)
    service = AgentService(agent)
    expected = args.count * (len(set(args.case)) if args.case else len(scenarios()))
    results = []
    print(f"Synthetic banking | {mode} | {'baseline' if args.baseline else 'v2'}", flush=True)
    print("CASE                      SEED  DB  ACTION  TURNS  LLM  GUARD  STOP")
    for seed in range(args.seed, args.seed + args.count):
        for case in scenarios(seed):
            if args.case and case.name not in args.case:
                continue
            started = time.monotonic()
            agent.exported.clear()
            row = episode(service, case)
            if not agent.exported.wait(5):
                raise RuntimeError("Timed out waiting for trace export")
            row["duration_s"] = round(time.monotonic() - started, 3)
            stats = read_stats(agent.directory / f"{row['task']}.jsonl")
            row.update(
                byok_calls=stats.byok,
                llm_calls=stats.responses,
                guards=stats.guards,
                tools=dict(stats.tools),
            )
            for field, key in (
                ("input_tokens", "prompt"),
                ("output_tokens", "completion"),
                ("cached_input_tokens", "cached"),
                ("cost_usd", "cost"),
                ("upstream_cost_usd", "upstream"),
            ):
                row[field] = (
                    stats.values[key]
                    if stats.responses and stats.observed[key] == stats.responses
                    else None
                )
            results.append(row)
            print(
                f"{case.name:25} {seed:4d}   {int(row['db'])}       {int(row['action'])} "
                f"{row['turns']:6d} {stats.responses:4d} {stats.guards:6d}  "
                f"{row['stop']} {' '.join(row['reasons'])}",
                flush=True,
            )
            report = {
                "planner": mode,
                "suite": args.suite,
                "model": agent.model if args.live else None,
                "baseline": args.baseline,
                "passed": sum(r["db"] and r["action"] for r in results),
                "total": len(results),
                "expected": expected,
                "results": results,
            }
            (agent.directory / "validation.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            if args.live and (not stats.responses or row["cost_usd"] is None):
                print("Missing inference usage. Stopping validation.")
                return 2
            if (
                args.live
                and agent.model != LUNA
                and sum(r["cost_usd"] for r in results) >= 0.02
                and len(results) < expected
            ):
                print("OpenRouter spend threshold reached.")
                return 2
            if args.live and agent.model == LUNA:
                if agent.route_error or not stats.responses or row["upstream_cost_usd"] is None:
                    print(agent.route_error or "Missing Luna usage. Stopping validation.")
                    return 2
                spent = sum(r["upstream_cost_usd"] for r in results)
                print(
                    f"BYOK {stats.byok}/{stats.responses} | OpenAI USD so far {spent:.8f}",
                    flush=True,
                )
                if spent >= 0.05 and len(results) < expected:
                    print("Luna spend threshold reached. Stopping before next episode.")
                    return 2
    passed = sum(r["db"] and r["action"] for r in results)
    print(f"Passed {passed}/{len(results)} | {agent.directory}/validation.json")
    return int(passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
