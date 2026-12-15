"""Build a page for browsing problems, the model's code and how each test went.

    python -m eval.viewer                       # writes runs/viewer.html; open it in a browser
    python -m eval.viewer --judge abc397_a ...  # also record test-by-test results (needs Docker)
    python -m eval.viewer --judge all

Reads the results under runs/baseline/. Test-by-test results are cached next to them in
<split>.details.jsonl, so each attempt is only re-run once.
"""

import argparse
import json
from functools import partial
from pathlib import Path

from eval.prompting import extract_code

RESULTS = Path("runs/baseline")
PROBLEMS = Path("data/problems")
TEMPLATE = Path(__file__).with_name("viewer.html")
OUT = Path("runs/viewer.html")
SPLITS = {"heldout": "AtCoder test set", "codeforces": "Codeforces test set", "dev": "Dev split"}
MODELS = {  # results folder -> what the page calls it
    "Qwen2.5-Coder-1.5B-Instruct": "before training", "base-dev": "before training",
    "grpo-main": "after training", "grpo-main-dev": "after training",
    "qwen2.5-coder-32b": "32B, not trained by us",
}
SHOWN_CHARS = 1500  # of a sample input or expected output


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def find_runs() -> list[Path]:
    return sorted(p for p in RESULTS.glob("*/*.jsonl")
                  if p.stem in SPLITS and not p.parent.name.startswith("smoke"))


def problem_url(problem_id: str) -> str | None:
    if problem_id.startswith("cf_"):
        _, contest, index = problem_id.split("_", 2)
        return f"https://codeforces.com/contest/{contest}/problem/{index}"
    if problem_id.startswith(("abc", "arc", "agc")):
        return f"https://atcoder.jp/contests/{problem_id.rsplit('_', 1)[0]}/tasks/{problem_id}"
    return None


def load_problem(problem_id: str) -> dict:
    return json.loads((PROBLEMS / f"{problem_id}.json").read_text(encoding="utf-8"))


def collect() -> dict:
    """Everything the page shows, with each problem stored once however many runs include it."""
    runs, problems = [], {}
    for path in find_runs():
        details = {(d["id"], d["attempt"]): d
                   for d in read_jsonl(path.with_name(f"{path.stem}.details.jsonl"))}
        rows = []
        for r in read_jsonl(path):
            pid = r["id"]
            if pid not in problems:
                p = load_problem(pid)
                problems[pid] = {
                    "title": p["title"], "statement": p["statement"], "url": problem_url(pid),
                    "tags": p.get("tags") or [], "hidden": len(p["tests"]["hidden"]),
                    "samples": [{k: t[k][:SHOWN_CHARS] for k in ("input", "output")}
                                for t in p["tests"]["public"]],
                }
            attempts = []
            for i, (verdict, reply) in enumerate(zip(r["verdicts"], r["replies"], strict=True)):
                d = details.get((pid, i))
                attempts.append({
                    "verdict": verdict,
                    "code": extract_code(reply),
                    "reply": None if extract_code(reply) else reply,
                    "details": d and {k: d[k] for k in ("hidden", "samples", "log")},
                })
            rows.append({"id": pid, "difficulty": r["difficulty"], "correct": r["correct"],
                         "attempts": attempts})
        model = MODELS.get(path.parent.name, path.parent.name)
        runs.append({"name": f"{SPLITS[path.stem]} · {model}", "rows": rows})
    return {"runs": runs, "problems": problems}


def render(data: dict) -> str:
    # The text comes from a model and from downloaded datasets. Escaping "<" stops it from
    # closing the script tag; the page then inserts it as plain text only.
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", blob)


def judge_attempt(pool, problem: dict, code: str) -> dict:
    limit = problem["time_limit"]
    hidden = pool.judge_tests(code, problem["tests"]["hidden"], time_limit=limit, detail=True)
    samples = pool.judge_tests(code, problem["tests"]["public"], time_limit=limit, detail=True)
    return {
        "hidden": [t["verdict"] for t in hidden.get("per_test", [])],
        "samples": [{"verdict": t["verdict"], "output": t["output"]}
                    for t in samples.get("per_test", [])],
        "log": hidden["log"][-2000:],
    }


def judge(wanted: list[str], pool_size: int) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from judge.pool import Pool

    with Pool(size=pool_size) as pool, ThreadPoolExecutor(pool_size) as ex:
        for path in find_runs():
            cache = path.with_name(f"{path.stem}.details.jsonl")
            done = {(d["id"], d["attempt"]) for d in read_jsonl(cache)}
            for r in read_jsonl(path):
                if "all" not in wanted and r["id"] not in wanted:
                    continue
                problem = load_problem(r["id"])
                jobs = [(i, code) for i, reply in enumerate(r["replies"])
                        if (r["id"], i) not in done and (code := extract_code(reply))]
                results = ex.map(partial(judge_attempt, pool, problem), [code for _, code in jobs])
                with open(cache, "a", encoding="utf-8") as f:
                    for (i, _), result in zip(jobs, results, strict=True):
                        f.write(json.dumps({"id": r["id"], "attempt": i, **result}) + "\n")
                print(f"{path.parent.name} {r['id']}: {len(jobs)} attempts judged", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="+", metavar="ID", help="problem IDs, or 'all'")
    ap.add_argument("--pool-size", type=int, default=24)
    args = ap.parse_args()
    if args.judge:
        judge(args.judge, args.pool_size)
    data = collect()
    OUT.write_text(render(data), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(data['problems'])} problems)")


if __name__ == "__main__":
    main()
