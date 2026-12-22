import json

import agent.viewer as viewer

PUBLIC_WA = {"verdict": "WA", "passed": 1, "total": 2, "first_fail": {"test": 1, "verdict": "WA"},
             "compile_log": ""}
PUBLIC_AC = {"verdict": "AC", "passed": 2, "total": 2, "first_fail": None, "compile_log": ""}


def attempt(turn, code, public):
    return {"turn": turn, "reply": f"```cpp\n{code}\n```" if code else "no code", "code": code,
            "public": public, "tokens": 10}


TRACE = {"id": "p1", "mode": "repair", "tokens": 20, "public_ac": True, "correct": True,
         "final": {"verdict": "AC", "passed": 5, "total": 5},
         "attempts": [attempt(1, "bad", PUBLIC_WA), attempt(2, "good", PUBLIC_AC)]}


def test_feedback_shown_only_between_attempts():
    v = viewer.trace_view(TRACE)
    assert "test 2" in v["turns"][0]["feedback"]
    assert v["turns"][1]["feedback"] is None  # solved, nothing followed


def test_best_of_k_shows_no_feedback():
    v = viewer.trace_view({**TRACE, "mode": "best_of_k"})
    assert all(t["feedback"] is None for t in v["turns"])


def test_collect_and_render_escape_model_text(tmp_path, monkeypatch):
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / "p1.json").write_text(
        json.dumps({"title": "Add", "statement": "a </script> b"}))
    run = tmp_path / "runs" / "demo"
    run.mkdir(parents=True)
    evil = {**TRACE, "attempts": [attempt(1, "</script><b>x", PUBLIC_AC)]}
    (run / "dev.traces.jsonl").write_text(json.dumps(evil) + "\n")
    monkeypatch.setattr(viewer, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(viewer, "PROBLEMS", tmp_path / "problems")
    data = viewer.collect()
    assert data["runs"][0]["name"] == "demo · dev" and "p1" in data["problems"]
    page = viewer.render(data)
    assert page.count("</script>") == 2  # the page's own two; none from the data
