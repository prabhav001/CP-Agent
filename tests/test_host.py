"""Host-side logic. No Docker needed."""

import asyncio
import json

import pytest
from mcp import Client

from judge.mcp_server import build_server
from judge.problems import ProblemStore
from judge.verdict import score

TESTS = [{"input": "1 2\n", "output": "3\n"}, {"input": "2 2\n", "output": "4\n"}]


def report(*runs, compile_ok=True):
    lines = [{"compile_ok": compile_ok, "log": "" if compile_ok else "error: x"}]
    lines += [{"status": s, "ms": 5, "stdout": out} for s, out in runs]
    return "\n".join(map(json.dumps, lines))


def test_all_correct_ignores_whitespace():
    r = score(report(("OK", "3"), ("OK", " 4 \n\n")), TESTS)
    assert (r["verdict"], r["passed"]) == ("AC", 2)


def test_partial_credit_and_first_fail():
    r = score(report(("OK", "3"), ("OK", "5")), TESTS)
    assert (r["verdict"], r["passed"], r["first_fail"]["test"]) == ("WA", 1, 1)


def test_compile_error():
    assert score(report(compile_ok=False), TESTS)["verdict"] == "CE"


def test_early_stop_after_timeout_counts_rest_as_failed():
    r = score(report(("TLE", "")), TESTS)
    assert (r["verdict"], r["passed"], r["total"]) == ("TLE", 0, 2)


@pytest.mark.parametrize("bad", ["", "garbage", report(("OK", "3"))])
def test_incomplete_report_is_rejected(bad):
    with pytest.raises(ValueError):
        score(bad, TESTS)


@pytest.mark.parametrize("bad_id", ["../secret", "a/b", "a\\b", ""])
def test_problem_id_cannot_escape_store(tmp_path, bad_id):
    with pytest.raises(ValueError):
        ProblemStore(tmp_path).get(bad_id)


def test_mcp_tool_returns_verdict_without_test_data():
    class FakePool:
        def judge(self, problem_id, code, tests):
            return score(report(("OK", "3"), ("OK", "SECRET")), TESTS)

    async def call():
        async with Client(build_server(lambda: FakePool())) as client:
            return await client.call_tool("run_tests", {"problem_id": "p1", "code": "x"})

    result = asyncio.run(call())
    assert not result.is_error
    text = result.content[0].text
    assert json.loads(text)["first_fail"] == {"test": 1, "verdict": "WA"}
    assert "SECRET" not in text
