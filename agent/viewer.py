"""Build a page for browsing agent runs: each problem's attempts, the verdict on each, the
feedback the model was given, and the final result on the hidden tests.

    python -m agent.viewer          # writes runs/agent-viewer.html; open it in a browser

Reads the traces under runs/agent/. No Docker needed: the traces already hold every verdict.
"""

import json
from pathlib import Path

from agent.loop import feedback
from eval.baseline import read_results

RUNS = Path("runs/agent")
PROBLEMS = Path("data/problems")
TEMPLATE = Path(__file__).with_name("viewer.html")
OUT = Path("runs/agent-viewer.html")


def trace_view(trace: dict) -> dict:
    """One trace as the page shows it. The feedback after an attempt is rebuilt from its
    verdict (repair mode only; best-of-k gives none)."""
    turns = []
    repair = trace["mode"] == "repair"
    for i, a in enumerate(trace["attempts"]):
        last = i == len(trace["attempts"]) - 1
        ended = a["public"] is not None and a["public"]["verdict"] == "AC"
        turns.append({
            "turn": a["turn"], "tokens": a["tokens"], "code": a["code"],
            "reply": None if a["code"] else a["reply"], "public": a["public"],
            "feedback": feedback(a["public"]) if repair and not (last or ended) else None,
        })
    return {"id": trace["id"], "correct": trace["correct"], "tokens": trace["tokens"],
            "final": trace["final"], "turns": turns}


def collect() -> dict:
    runs, problems = [], {}
    for path in sorted(RUNS.glob("*/*.traces.jsonl")):
        rows = []
        for t in read_results(path):
            pid = t["id"]
            if pid not in problems:
                p = json.loads((PROBLEMS / f"{pid}.json").read_text(encoding="utf-8"))
                problems[pid] = {"title": p["title"], "statement": p["statement"]}
            rows.append(trace_view(t))
        split = path.name.removesuffix(".traces.jsonl")
        runs.append({"name": f"{path.parent.name} · {split}",
                     "rows": rows})
    return {"runs": runs, "problems": problems}


def render(data: dict) -> str:
    # Text comes from a model and from datasets. Escaping "<" stops it closing the script tag;
    # the page inserts everything as plain text.
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", blob)


def main() -> None:
    data = collect()
    OUT.write_text(render(data), encoding="utf-8")
    print(f"wrote {OUT} ({len(data['runs'])} runs, {len(data['problems'])} problems)")


if __name__ == "__main__":
    main()
