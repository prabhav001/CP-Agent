"""The repair agent: write a program, run it on the public tests through the MCP judge, read the
verdict, try again. And the baseline it is compared against, best-of-k, which gets the same number
of attempts but no feedback.

The model and the judge are plugged in as two small callables, so the loop is tested without a
GPU or Docker:

    generate(messages) -> Reply            (blocking; run in a thread)
    judge(problem_id, code, tests) -> dict (async; what the MCP tool returns)

The agent only ever sees public-test feedback. The hidden tests are run once at the end, on the
program it hands in, and the result goes to the trace, never into the conversation.
"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from eval.prompting import extract_code, messages

COMPILE_LOG_CHARS = 1500


@dataclass
class Reply:
    text: str
    tokens: int = 0  # generated tokens, for the equal-compute comparison


Generate = Callable[[list[dict]], Reply]
Judge = Callable[[str, str, str], Awaitable[dict]]


def feedback(result: dict | None) -> str:
    """The message that tells the model how its last attempt did. Public tests only."""
    if result is None:
        return ("Your reply had no ```cpp code block. Reply with the complete corrected program "
                "in a single ```cpp code block.")
    verdict = result["verdict"]
    if verdict == "CE":
        log = result["compile_log"][:COMPILE_LOG_CHARS]
        body = f"Your program did not compile:\n```\n{log}\n```"
    else:
        fail = result["first_fail"]
        names = {"WA": "wrong answer", "RE": "a runtime error", "TLE": "time limit exceeded",
                 "MLE": "memory limit exceeded"}
        what = names.get(fail["verdict"], fail["verdict"])
        body = (f"Your program passed {result['passed']} of {result['total']} public tests. "
                f"It failed test {fail['test'] + 1} with {what}.")
    return (body + "\nFix the program. Reply with the complete corrected program in a single "
            "```cpp code block.")


def _better(a: dict | None, b: dict | None) -> bool:
    """Is attempt a at least as good as b? More public tests passed, a compiled one over none."""
    if b is None:
        return True
    if a is None:
        return False
    return a["passed"] >= b["passed"]


async def _final(problem_id: str, code: str | None, judge: Judge) -> dict | None:
    return None if code is None else await judge(problem_id, code, "hidden")


def _pick(attempts: list[dict]) -> dict | None:
    """The attempt to hand in: the one passing the most public tests, the latest among ties."""
    best = None
    for a in attempts:
        if a["code"] is not None and _better(a["public"], best and best["public"]):
            best = a
    return best


def _summary(problem_id: str, mode: str, attempts: list[dict], final: dict | None) -> dict:
    return {"id": problem_id, "mode": mode, "attempts": attempts,
            "tokens": sum(a["tokens"] for a in attempts),
            "public_ac": any(a["public"] and a["public"]["verdict"] == "AC" for a in attempts),
            "final": final and {k: final[k] for k in ("verdict", "passed", "total")},
            "correct": bool(final and final["verdict"] == "AC")}


async def repair(problem_id: str, statement: str, generate: Generate, judge: Judge,
                 max_turns: int = 4) -> dict:
    """Up to max_turns attempts. Stops at the first program that passes every public test.

    Each turn sees the problem, its own last reply and the feedback on it, not the whole history:
    the models here have an 8k window and older attempts mostly repeat the same mistake.
    """
    prompt = messages(statement)
    convo = prompt
    attempts: list[dict] = []
    for turn in range(1, max_turns + 1):
        reply = await asyncio.to_thread(generate, convo)
        code = extract_code(reply.text)
        public = None if code is None else await judge(problem_id, code, "public")
        attempts.append({"turn": turn, "reply": reply.text, "code": code, "public": public,
                         "tokens": reply.tokens})
        if public is not None and public["verdict"] == "AC":
            break
        convo = [*prompt, {"role": "assistant", "content": reply.text},
                 {"role": "user", "content": feedback(public)}]
    chosen = _pick(attempts)
    final = await _final(problem_id, chosen and chosen["code"], judge)
    return _summary(problem_id, "repair", attempts, final)


async def best_of_k(problem_id: str, statement: str, generate: Generate, judge: Judge,
                    k: int = 4) -> dict:
    """The same number of attempts, each from the original prompt, with no feedback. The public
    tests only choose which sample to hand in, the way the agent's choice is made."""
    prompt = messages(statement)
    attempts: list[dict] = []
    for turn in range(1, k + 1):
        reply = await asyncio.to_thread(generate, prompt)
        code = extract_code(reply.text)
        public = None if code is None else await judge(problem_id, code, "public")
        attempts.append({"turn": turn, "reply": reply.text, "code": code, "public": public,
                         "tokens": reply.tokens})
        if public is not None and public["verdict"] == "AC":
            break
    chosen = _pick(attempts)
    final = await _final(problem_id, chosen and chosen["code"], judge)
    return _summary(problem_id, "best_of_k", attempts, final)


class McpJudge:
    """The judge as an MCP client. By default it starts `python -m judge.mcp_server` itself;
    pass a server object to talk to it in-process (tests)."""

    def __init__(self, server=None, pool_size: int = 4, problems: str = "data/problems"):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        if server is None:
            server = StdioServerParameters(
                command=sys.executable, args=["-m", "judge.mcp_server"],
                env={"CP_PROBLEMS": problems, "CP_POOL_SIZE": str(pool_size)})
        self._client = Client(server)

    async def __aenter__(self) -> "McpJudge":
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.__aexit__(*exc)

    async def __call__(self, problem_id: str, code: str, tests: str) -> dict:
        result = await self._client.call_tool(
            "run_tests", {"problem_id": problem_id, "code": code, "tests": tests})
        if result.is_error:
            raise RuntimeError(f"judge error: {result.content[0].text}")
        return json.loads(result.content[0].text)
