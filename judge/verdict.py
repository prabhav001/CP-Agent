"""Turn the sandbox runner's output into a verdict. Runs on the host, which holds the answers."""

import json


def same_output(got: str, expected: str) -> bool:
    """Token-wise comparison: whitespace differences are ignored."""
    return got.split() == expected.split()


def score(runner_stdout: str, tests: list[dict], detail: bool = False) -> dict:
    """Combine the runner's JSON lines with the expected outputs.

    With detail, the result also lists each test that ran: its verdict, time and the start of its
    output. That is for people looking at results; the agent must never see it for hidden tests.

    Raises ValueError if the output is not a complete runner report.
    """
    lines = [json.loads(line) for line in runner_stdout.splitlines() if line.strip()]
    if not lines or "compile_ok" not in lines[0]:
        raise ValueError("runner produced no compile report")
    head, runs = lines[0], lines[1:]
    total = len(tests)
    if not head["compile_ok"]:
        return {"verdict": "CE", "passed": 0, "total": total, "first_fail": None,
                "log": head["log"], **({"per_test": []} if detail else {})}

    passed, timeouts, first_fail = 0, 0, None
    per_test = []
    for i, (test, run) in enumerate(zip(tests, runs, strict=False)):
        verdict = run["status"]
        if verdict == "OK":
            verdict = "AC" if same_output(run["stdout"], test["output"]) else "WA"
        timeouts += verdict == "TLE"
        if detail:
            per_test.append({"verdict": verdict, "ms": run["ms"],
                             "output": run.get("stdout", "")[:500]})
        if verdict == "AC":
            passed += 1
        elif first_fail is None:
            first_fail = {"test": i, "verdict": verdict, "ms": run["ms"]}

    # Fewer runs than tests is only legitimate after the runner gave up on timeouts.
    if len(runs) < total and timeouts == 0:
        raise ValueError("runner stopped early")
    verdict = "AC" if passed == total else first_fail["verdict"]
    return {"verdict": verdict, "passed": passed, "total": total, "first_fail": first_fail,
            "log": "", **({"per_test": per_test} if detail else {})}
