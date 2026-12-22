"""Compare agent runs on the problems they share: how often each is correct, the paired
difference with a 95% interval, and the generation each one used.

    python -m agent.compare --split dev agent-32b-repair agent-32b-bestofk

The first run is the one being tested (the repair agent), the rest are compared against it. Both
runs should use the same model and the same number of attempts, so that the only difference is
the feedback. Tokens are reported so equal compute can be checked, not assumed.
"""

import argparse
import json
from pathlib import Path

from eval.baseline import read_results
from eval.metrics import bootstrap_ci

RUNS = Path("runs/agent")


def load(name: str, split: str) -> dict[str, dict]:
    return {t["id"]: t for t in read_results(RUNS / name / f"{split}.traces.jsonl")}


def describe(traces: list[dict]) -> dict:
    correct = [float(t["correct"]) for t in traces]
    low, high = bootstrap_ci(correct)
    return {"problems": len(traces), "correct": sum(correct) / len(correct),
            "ci95": [low, high],
            "public_ac": sum(t["public_ac"] for t in traces) / len(traces),
            "attempts": sum(len(t["attempts"]) for t in traces) / len(traces),
            "tokens": sum(t["tokens"] for t in traces) / len(traces)}


def paired_difference(a: list[dict], b: list[dict]) -> dict:
    """Mean of (a correct - b correct) over the same problems, with a bootstrap interval."""
    diff = [float(x["correct"]) - float(y["correct"]) for x, y in zip(a, b, strict=True)]
    low, high = bootstrap_ci(diff)
    return {"difference": sum(diff) / len(diff), "ci95": [low, high],
            "only_first": sum(d > 0 for d in diff), "only_second": sum(d < 0 for d in diff)}


def compare(first: str, others: list[str], split: str) -> dict:
    runs = {name: load(name, split) for name in [first, *others]}
    shared = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not shared:
        raise SystemExit("the runs have no problems in common")
    ordered = {name: [r[i] for i in shared] for name, r in runs.items()}
    out = {"shared_problems": len(shared),
           "runs": {name: describe(ts) for name, ts in ordered.items()}}
    out["against"] = {name: paired_difference(ordered[first], ordered[name]) for name in others}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("names", nargs="+", metavar="NAME", help="the agent run, then what to compare")
    args = ap.parse_args()
    if len(args.names) < 2:
        raise SystemExit("give the agent run and at least one run to compare it with")
    print(json.dumps(compare(args.names[0], args.names[1:], args.split), indent=2))


if __name__ == "__main__":
    main()
