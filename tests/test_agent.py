"""The agent loop with a fake model and an in-process MCP judge. No GPU, no Docker."""

import asyncio
import json

from agent.loop import McpJudge, Reply, best_of_k, feedback, repair
from judge.mcp_server import build_server
from judge.verdict import score

TESTS = [{"input": "1 2\n", "output": "3\n"}, {"input": "2 2\n", "output": "4\n"}]
GOOD, BAD, BROKEN = "good", "bad", "broken"


class FakePool:
    """GOOD passes everything, BAD fails the second test, BROKEN does not compile."""

    def __init__(self):
        self.calls = []

    def judge(self, problem_id, code, tests):
        code = code.strip()
        self.calls.append((code, tests))
        if code == BROKEN:
            report = '{"compile_ok": false, "log": "error: expected ;"}'
        else:
            out = "4" if code == GOOD else "5"
            report = ('{"compile_ok": true, "log": ""}\n{"status": "OK", "ms": 1, "stdout": "3"}\n'
                      '{"status": "OK", "ms": 1, "stdout": "' + out + '"}')
        return score(report, TESTS)


def block(code):
    return f"```cpp\n{code}\n```"


def scripted(*texts):
    """A fake model that gives these replies in order and records what it was shown."""
    seen, it = [], iter(texts)

    def generate(msgs):
        seen.append(msgs)
        return Reply(next(it), tokens=10)

    generate.seen = seen
    return generate


def run(coro_fn, pool):
    async def go():
        async with McpJudge(build_server(lambda: pool)) as judge:
            return await coro_fn(judge)

    return asyncio.run(go())


def test_repair_fixes_a_compile_error_then_a_wrong_answer():
    pool, gen = FakePool(), scripted(block(BROKEN), block(BAD), block(GOOD))
    trace = run(lambda j: repair("p1", "Add.", gen, j, max_turns=4), pool)
    assert [a["public"]["verdict"] for a in trace["attempts"]] == ["CE", "WA", "AC"]
    assert trace["correct"] and trace["tokens"] == 30
    # Turn 2 saw the compile log; turn 3 saw the failing test number. Neither saw test data.
    assert "expected ;" in gen.seen[1][-1]["content"]
    assert "passed 1 of 2" in gen.seen[2][-1]["content"] and "test 2" in gen.seen[2][-1]["content"]
    assert len(gen.seen[2]) == 4  # prompt (2) + its last reply + feedback, not the whole history


def test_hidden_tests_are_run_once_and_only_at_the_end():
    pool, gen = FakePool(), scripted(block(BAD), block(GOOD))
    run(lambda j: repair("p1", "Add.", gen, j), pool)
    assert [t for _, t in pool.calls] == ["public", "public", "hidden"]


def test_gives_up_after_max_turns_and_hands_in_the_best_attempt():
    pool, gen = FakePool(), scripted(block(BAD), block(BROKEN), block(BAD))
    trace = run(lambda j: repair("p1", "Add.", gen, j, max_turns=3), pool)
    assert len(trace["attempts"]) == 3 and not trace["correct"]
    assert trace["final"]["verdict"] == "WA"  # the compile error was not handed in


def test_reply_without_code_gets_a_reminder():
    pool, gen = FakePool(), scripted("I think it is 3.", block(GOOD))
    trace = run(lambda j: repair("p1", "Add.", gen, j), pool)
    assert trace["attempts"][0]["public"] is None and trace["correct"]
    assert "no ```cpp code block" in gen.seen[1][-1]["content"]


def test_best_of_k_gets_no_feedback():
    pool, gen = FakePool(), scripted(block(BAD), block(BROKEN), block(GOOD))
    trace = run(lambda j: best_of_k("p1", "Add.", gen, j, k=3), pool)
    assert trace["correct"] and trace["mode"] == "best_of_k"
    assert all(len(m) == 2 for m in gen.seen)  # always the original prompt


def test_feedback_never_contains_test_data():
    text = feedback({"verdict": "WA", "passed": 1, "total": 2,
                     "first_fail": {"test": 1, "verdict": "WA"}, "compile_log": ""})
    assert "test 2" in text and "wrong answer" in text


def test_compare_pairs_problems_and_reports_tokens(tmp_path, monkeypatch):
    import agent.compare as cmp

    def trace(pid, correct, tokens, attempts=2):
        return {"id": pid, "correct": correct, "public_ac": correct, "tokens": tokens,
                "attempts": [{}] * attempts}

    rows = {"agent": [trace("a", True, 100), trace("b", True, 300), trace("c", False, 200)],
            "bok": [trace("a", True, 90), trace("b", False, 310), trace("d", True, 5)]}
    for name, traces in rows.items():
        d = tmp_path / name
        d.mkdir()
        (d / "dev.traces.jsonl").write_text("\n".join(json.dumps(t) for t in traces))
    monkeypatch.setattr(cmp, "RUNS", tmp_path)
    out = cmp.compare("agent", ["bok"], "dev")
    assert out["shared_problems"] == 2  # d and c are not in both
    assert out["against"]["bok"]["difference"] == 0.5
    assert out["against"]["bok"]["only_first"] == 1
    assert out["runs"]["agent"]["tokens"] == 200
