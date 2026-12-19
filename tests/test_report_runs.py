"""Offline tests for the local task report."""

import json

from report_runs import main


def test_latest_nonempty_run(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    run = root / "20261219-120000-abc"
    run.mkdir(parents=True)
    (root / "20261219-130000-xyz").mkdir()
    tool = {"function": {"name": "lookup", "arguments": "private"}}
    rows = [
        {"event": "platform", "message": "private"},
        {
            "event": "response",
            "seconds": 0.25,
            "response": {
                "usage": {"prompt_tokens": 40, "completion_tokens": 3, "cost": 0.00001234},
                "choices": [{"message": {"tool_calls": [tool, tool]}}],
            },
        },
        {"event": "assistant", "message": {"tool_calls": [tool]}},
        {"event": "end", "reason": "done", "last_message": "private"},
    ]
    (run / "task_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "task_2.jsonl").write_text(
        '{"event":"retry"}\n{"event":"response","seconds":1,"response":{}}\n'
        '{"event":"error","error":"private"}\n{"event":'
    )
    main([])
    output = capsys.readouterr().out
    assert "private" not in output
    lines = [" ".join(line.split()) for line in output.splitlines()]
    assert lines[2] == "task_1 done 1 0.25 40 3 0.00001234 0 0 0 lookup=1"
    assert lines[3] == "task_2 open 1 1.00 - - - 1 1 1 -"
    assert lines[4] == "TOTAL - 2 1.25 40* 3* 0.00001234* 1 1 1 lookup=1"


def test_one_task(tmp_path, capsys):
    task = tmp_path / "task_3.jsonl"
    task.write_text('{"event":"end","reason":"run_timeout"}\n')
    main([str(task)])
    assert "run_timeout" in capsys.readouterr().out


def test_no_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    main([])
    assert "No task logs" in capsys.readouterr().out
