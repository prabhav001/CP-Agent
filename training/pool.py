"""Build the training pool and dev split from the baseline results on training candidates.

    python -m training.pool

Keeps problems the base model solves 10-60% of the time. About one in six goes to the dev split,
which is never trained on. The split depends only on the problem ID, so it stays stable when the
pool grows.
"""

import argparse
import hashlib
import json
from pathlib import Path

from eval.baseline import POOL_BAND, read_results

RESULTS = Path("runs/baseline/Qwen2.5-Coder-1.5B-Instruct/train.jsonl")
POOL = Path("data/train_pool.jsonl")
DEV = Path("data/dev_split.jsonl")
FIGURE = Path("docs/figures/train_solve_rate.png")


def in_band(result: dict) -> bool:
    return POOL_BAND[0] <= result["correct"] / result["n"] <= POOL_BAND[1]


def is_dev(problem_id: str) -> bool:
    return hashlib.sha256(problem_id.encode()).digest()[0] % 6 == 0


def split_pool(results: list[dict]) -> tuple[list[dict], list[dict]]:
    """(training problems, dev problems), both limited to the solve-rate band."""
    train, dev = [], []
    for r in results:
        if in_band(r):
            entry = {"id": r["id"], "difficulty": r["difficulty"],
                     "solve_rate": r["correct"] / r["n"]}
            (dev if is_dev(r["id"]) else train).append(entry)
    return train, dev


def plot(results: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    n = results[0]["n"]
    counts = [sum(r["correct"] == c for r in results) for c in range(n + 1)]
    kept = [POOL_BAND[0] <= c / n <= POOL_BAND[1] for c in range(n + 1)]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(n + 1), counts, color=["#2a6fdb" if k else "#b8bec6" for k in kept])
    ax.bar_label(bars, fontsize=8)
    ax.set_xticks(range(n + 1))
    ax.set_xlabel(f"Correct samples out of {n}")
    ax.set_ylabel("Problems")
    ax.set_title(f"Base model solve rate on {len(results)} training candidates "
                 f"(blue: kept, {sum(map(in_band, results))})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()
    results = read_results(args.results)
    train, dev = split_pool(results)
    for path, entries in ((POOL, train), (DEV, dev)):
        path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    plot(results, FIGURE)
    print(f"{len(results)} candidates sampled: {len(train)} training, {len(dev)} dev")


if __name__ == "__main__":
    main()
