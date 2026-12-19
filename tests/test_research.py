from agent_v2.research import Research


def test_search_progress_depends_on_results_not_number_of_queries():
    state = Research({})

    def search(line, text="hit"):
        state.search({"matches": [{"line": line, "path": "doc", "text": text}]}, line)

    for n in range(1, 15):
        search(n)
        assert not state.guidance(n)
    search(14)
    search(14, "revised")
    state.search({"matches": []}, 15)
    assert not state.guidance(15)
    search(14, "revised")
    hint = state.guidance(16)
    assert hint["search_review"] and hint["last_search"]["new_matches"] == 0
    state.reset()
    assert not state.guidance(17)
    for offset in [0, 4900, 0, 4900, 0]:
        state.recall(12, offset)
    assert state.guidance(18)["search_review"]
    assert not Research({}).guidance(18)


def test_time_and_turn_warnings_are_advisory(monkeypatch):
    monkeypatch.setattr("agent_v2.research.time.monotonic", lambda: 10)
    state = Research({"max_turns": 120, "run_timeout": "600s"})
    assert not state.guidance(20)
    assert "time_review" in state.guidance(110)
    monkeypatch.setattr("agent_v2.research.time.monotonic", lambda: 550)
    assert "time_review" in state.guidance(20)
