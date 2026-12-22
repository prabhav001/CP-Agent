"""The agent against the real judge: an MCP server subprocess, Docker sandboxes and a scripted
model that makes a wrong program, then a compile error, then a correct one.

Build the image first: docker build -t cp-judge judge
"""

import asyncio
import json
import os

from agent.loop import McpJudge, Reply, repair
from tests.test_sandbox import CORRECT, TESTS, prog, pytestmark  # noqa: F401  (skip rule)


def block(code):
    return f"```cpp\n{code}\n```"


def test_repair_through_the_real_judge(tmp_path):
    problem = {"id": "add", "time_limit": 2.0, "title": "Add",
               "tests": {"public": TESTS, "hidden": TESTS + [{"input": "0 0\n", "output": "0\n"}]}}
    (tmp_path / "add.json").write_text(json.dumps(problem))
    replies = iter([block(prog("int a,b; cin>>a>>b; cout<<a-b;")), block("int main( {"),
                    block(CORRECT)])
    seen = []

    def generate(msgs):
        seen.append(msgs[-1]["content"])
        return Reply(next(replies), tokens=5)

    async def go():
        async with McpJudge(pool_size=2, problems=str(tmp_path)) as judge:
            return await repair("add", "Add two numbers.", generate, judge, max_turns=4)

    os.environ.setdefault("PYTHONPATH", os.getcwd())
    trace = asyncio.run(go())
    assert [a["public"]["verdict"] for a in trace["attempts"]] == ["WA", "CE", "AC"]
    assert trace["correct"] and trace["final"]["total"] == 3
    assert "failed test" in seen[1] and "did not compile" in seen[2]
