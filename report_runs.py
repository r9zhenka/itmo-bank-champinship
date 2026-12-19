"""Show local BankAgent activity without printing prompts, arguments or tool results."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stats:
    end: str = "open"
    responses: int = 0
    retries: int = 0
    errors: int = 0
    skipped: int = 0
    tools: Counter[str] = field(default_factory=Counter)
    values: Counter = field(default_factory=Counter)
    observed: Counter[str] = field(default_factory=Counter)

    def record(self, row: dict[str, Any]) -> None:
        event = row["event"]
        if event == "response":
            usage = row["response"].get("usage") or {}
            self.responses += 1
            for key, value in (
                ("seconds", row.get("seconds")),
                ("prompt", usage.get("prompt_tokens")),
                ("completion", usage.get("completion_tokens")),
                ("cost", usage.get("cost")),
            ):
                if isinstance(value, (int, float)):
                    self.values[key] += value
                    self.observed[key] += 1
        elif event == "assistant":
            # Count calls selected by the agent, not all candidates in a raw response.
            for call in row["message"].get("tool_calls") or []:
                self.tools[call["function"]["name"]] += 1
        elif event == "retry":
            self.retries += 1
        elif event == "error":
            self.errors += 1
        elif event == "end":
            self.end = str(row["reason"])

    def add(self, stats: "Stats") -> None:
        self.responses += stats.responses
        self.retries += stats.retries
        self.errors += stats.errors
        self.skipped += stats.skipped
        self.tools.update(stats.tools)
        self.values.update(stats.values)
        self.observed.update(stats.observed)

    def metric(self, key: str, fmt: str = "") -> str:
        if not self.observed[key]:
            return "-"
        partial = "*" if self.observed[key] < self.responses else ""
        return format(self.values[key], fmt) + partial

    def display(self, name: str) -> None:
        tools = ", ".join(f"{tool}={count}" for tool, count in self.tools.most_common())
        print(
            f"{name:<10} {self.end:<12} {self.responses:>4} {self.metric('seconds', '.2f'):>8} "
            f"{self.metric('prompt'):>9} {self.metric('completion'):>8} "
            f"{self.metric('cost', '.8f'):>12} {self.retries:>5} {self.errors:>4} "
            f"{self.skipped:>4}  {tools or '-'}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", help="run directory or one task JSONL file")
    path = parser.parse_args(argv).path
    if path is None:
        path = max((p.parent for p in Path("runs").glob("*/task_*.jsonl")), default=None)
        if path is None:
            print("No task logs in runs/ yet.")
            return
    files = [path] if path.is_file() else sorted(path.glob("task_*.jsonl"))
    if not files:
        parser.error("No task logs at the specified path.")

    print(path)
    print(
        "TASK       END           LLM    LLM_s        IN      OUT          USD "
        "RETRY  ERR SKIP  TOOLS"
    )
    total = Stats(end="-")
    for file in files:
        stats = Stats()
        with file.open("rb") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    stats.record(row)
                except (ValueError, KeyError, AttributeError, TypeError):
                    # The agent may still be appending the last line.
                    stats.skipped += 1
        total.add(stats)
        stats.display(file.stem)
    total.display("TOTAL")
    print("LLM = responses, * = partial sum, SKIP = unreadable rows, open = no end event")


if __name__ == "__main__":
    main()
