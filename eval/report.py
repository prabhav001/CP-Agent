"""Collect every result in runs/ into docs/results.json (committed, so CI and the README can use
it) and print the tables.

    python -m eval.report

Scores come from runs/baseline/*/<split>.summary.json, training cost from the trainer state in
runs/grpo/*/ (GPU time is the sum of the logged step times), and the agent runs from
runs/agent/*/<split>.traces.jsonl.
"""

import json
from pathlib import Path

from eval.baseline import read_results

RUNS = Path("runs")
OUT = Path("docs/results.json")
SCORE_KEYS = ("pass@1", "pass@8", "never_solved", "in_pool_band", "output_tokens_per_problem",
              "samples_per_problem")


def scores() -> dict:
    out = {}
    for path in sorted((RUNS / "baseline").glob("*/*.summary.json")):
        if path.parent.name.startswith("smoke"):
            continue
        split = path.name.removesuffix(".summary.json")
        s = json.loads(path.read_text(encoding="utf-8"))
        out[f"{path.parent.name}/{split}"] = {k: s[k] for k in SCORE_KEYS if k in s}
    return out


def training() -> dict:
    out = {}
    for run in sorted((RUNS / "grpo").glob("*/")):
        if run.name.startswith("smoke"):
            continue
        states = sorted(run.glob("checkpoint-*/trainer_state.json"),
                        key=lambda p: int(p.parent.name.split("-")[1]))
        if not states or not (run / "final").exists():
            continue
        state = json.loads(states[-1].read_text(encoding="utf-8"))
        log = [x for x in state["log_history"] if "step_time" in x]
        settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
        out[run.name] = {
            "steps": state["global_step"],
            "gpu_hours": round(sum(x["step_time"] for x in log) / 3600, 2),
            "tokens_trained_on": state["num_input_tokens_seen"],
            "training_problems": settings["training_problems"],
            "peak_gpu_gb": settings["peak_gpu_gb"],
            "reward_first_100": round(sum(x["reward"] for x in log[:100]) / len(log[:100]), 3),
            "reward_last_100": round(sum(x["reward"] for x in log[-100:]) / len(log[-100:]), 3),
        }
    return out


def agents() -> dict:
    out = {}
    for path in sorted((RUNS / "agent").glob("*/*.traces.jsonl")):
        traces = read_results(path)
        n = len(traces)
        out[f"{path.parent.name}/{path.name.removesuffix('.traces.jsonl')}"] = {
            "problems": n, "correct": sum(t["correct"] for t in traces) / n,
            "tokens_per_problem": sum(t["tokens"] for t in traces) / n,
            "attempts_per_problem": sum(len(t["attempts"]) for t in traces) / n}
    return out


def collect() -> dict:
    return {"scores": scores(), "training": training(), "agents": agents()}


def table(results: dict) -> str:
    rows = ["| Run | pass@1 | 95% CI | pass@8 | Never solved |", "|---|---|---|---|---|"]
    for name, s in results["scores"].items():
        p = s["pass@1"]
        rows.append(f"| {name} | {p['mean']:.1%} | {p['ci95'][0]:.1%} to {p['ci95'][1]:.1%} "
                    f"| {s['pass@8']['mean']:.1%} | {s.get('never_solved', '')} |")
    return "\n".join(rows)


def main() -> None:
    results = collect()
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(table(results))
    for name, t in results["training"].items():
        print(f"{name}: {t['steps']} steps, {t['gpu_hours']} GPU hours, reward "
              f"{t['reward_first_100']} to {t['reward_last_100']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
