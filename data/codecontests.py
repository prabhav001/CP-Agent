"""Build training candidates from CodeContests.

    python -m data.codecontests [--limit N] [--pool-size N]

Needs Docker and the cp-judge image. A problem is kept only if one of its reference C++
solutions passes its tests in our judge, which removes broken tests, problems that accept
several answers, and problems our limits cannot handle.

Writes judge files to data/problems/ and the list to data/train_candidates.jsonl.
"""

import argparse
import collections
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data.dedup import HeldOutIndex
from data.livecodebench import MANIFEST as HELDOUT_MANIFEST
from data.livecodebench import PROBLEMS, TIME_LIMIT, checker_reason

REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
RAW = Path("data/raw/code_contests")
TRAIN_MANIFEST = Path("data/train_candidates.jsonl")

CPP = 2  # language code in the dataset card
SOURCES = {0: "unknown", 1: "codechef", 2: "codeforces", 3: "hackerearth", 4: "codejam",
           5: "atcoder", 6: "aizu"}
MAX_STATEMENT_CHARS = 4000  # keeps prompt plus completion short enough to train on
MIN_HIDDEN = 5
MAX_HIDDEN = 20             # the reward runs thousands of times, so keep it fast
MAX_TEST_CHARS = 100_000
MAX_SOLUTIONS_TRIED = 3


def _pairs(tests: dict) -> list[dict]:
    return [{"input": i, "output": o}
            for i, o in zip(tests["input"], tests["output"], strict=True)
            if o.strip() and len(i) + len(o) <= MAX_TEST_CHARS]


def reject_reason(row: dict) -> str | None:
    """Cheap filters that need no code execution."""
    if row["input_file"] or row["output_file"]:
        return "uses files"
    if row["is_description_translated"]:
        return "machine translated"
    statement = row["description"].strip()
    if not statement:
        return "no statement"
    if len(statement) > MAX_STATEMENT_CHARS:
        return "statement too long"
    if "interactive" in statement.lower():
        return "interactive"
    if checker_reason(statement):
        return "needs a checker"
    if CPP not in row["solutions"]["language"]:
        return "no C++ solution"
    return None


def convert(pid: str, row: dict) -> dict | None:
    """One CodeContests row to a judge problem file, or None if it has too few tests."""
    public = _pairs(row["public_tests"])
    seen = {t["input"] for t in public}
    hidden = []
    for t in _pairs(row["private_tests"]) + _pairs(row["generated_tests"]):
        if t["input"] not in seen:
            seen.add(t["input"])
            hidden.append(t)
    if not public or len(hidden) < MIN_HIDDEN:
        return None
    if len(hidden) > MAX_HIDDEN:
        hidden = random.Random(pid).sample(hidden, MAX_HIDDEN)  # same choice every run
    return {
        "id": pid,
        "source": f"codecontests/{SOURCES.get(row['source'], 'unknown')}",
        "release_date": None,  # not recorded; the dataset predates the split date
        "difficulty": row["cf_rating"] or None,
        "title": row["name"],
        "statement": row["description"],
        "time_limit": TIME_LIMIT,
        "tests": {"public": public, "hidden": hidden},
    }


def reference_solutions(row: dict) -> list[str]:
    sols = row["solutions"]
    return [s for lang, s in zip(sols["language"], sols["solution"], strict=True)
            if lang == CPP][:MAX_SOLUTIONS_TRIED]


def candidates(shards: list[Path], index: HeldOutIndex, stats: collections.Counter):
    """Yield (problem, reference solutions) for every row that passes the cheap filters."""
    import pyarrow.parquet as pq

    seen_statements = set()
    for shard in shards:
        number = shard.name.split("-")[1]
        row_no = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                pid = f"cc_{number}_{row_no:04d}"
                row_no += 1
                stats["rows"] += 1
                reason = reject_reason(row)
                problem = None if reason else convert(pid, row)
                if problem is None:
                    stats[reason or "too few tests"] += 1
                    continue
                key = " ".join(row["description"].split())
                if key in seen_statements:
                    stats["duplicate"] += 1
                    continue
                seen_statements.add(key)
                overlap = index.overlap(row["name"], row["description"])
                if overlap:
                    stats[f"overlaps held-out: {overlap}"] += 1
                    continue
                yield problem, reference_solutions(row)


def verify(pool, problem: dict, solutions: list[str]) -> bool:
    tests = problem["tests"]["public"] + problem["tests"]["hidden"]
    return any(
        pool.judge_tests(code, tests, time_limit=problem["time_limit"],
                         max_timeouts=1)["verdict"] == "AC"
        for code in solutions
    )


def load_heldout() -> list[dict]:
    ids = [json.loads(line)["id"]
           for line in HELDOUT_MANIFEST.read_text(encoding="utf-8").splitlines()]
    return [json.loads((PROBLEMS / f"{i}.json").read_text(encoding="utf-8")) for i in ids]


def main() -> None:
    from judge.pool import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="stop after this many candidates (for a trial run)")
    ap.add_argument("--pool-size", type=int, default=24)
    args = ap.parse_args()

    shards = sorted(RAW.glob("train-*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {RAW}")
    stats: collections.Counter = collections.Counter()
    stream = candidates(shards, HeldOutIndex(load_heldout()), stats)
    entries = []

    def handle(item):
        problem, solutions = item
        return problem if verify(pool, problem, solutions) else None

    with Pool(size=args.pool_size) as pool, ThreadPoolExecutor(args.pool_size) as ex:
        done = False
        while not done:
            # Work in chunks so only a few problems' tests are in memory at once.
            chunk = []
            for item in stream:
                chunk.append(item)
                stats["candidates"] += 1
                done = stats["candidates"] == args.limit
                if done or len(chunk) == args.pool_size * 8:
                    break
            else:
                done = True
            for problem in ex.map(handle, chunk):
                if problem is None:
                    stats["no reference solution passed"] += 1
                    continue
                body = json.dumps(problem, ensure_ascii=False, sort_keys=True).encode("utf-8")
                (PROBLEMS / f"{problem['id']}.json").write_bytes(body)
                entries.append({
                    "id": problem["id"],
                    "split": "train_candidate",
                    "source": problem["source"],
                    "difficulty": problem["difficulty"],
                    "n_public": len(problem["tests"]["public"]),
                    "n_hidden": len(problem["tests"]["hidden"]),
                    "sha256": hashlib.sha256(body).hexdigest(),
                })
            print(f"rows {stats['rows']}  candidates {stats['candidates']}  "
                  f"verified {len(entries)}", flush=True)

    entries.sort(key=lambda e: e["id"])
    out = TRAIN_MANIFEST if args.limit is None else RAW / "trial_manifest.jsonl"
    out.write_bytes("".join(json.dumps(e) + "\n" for e in entries).encode("utf-8"))
    print(f"\n{len(entries)} verified problems written to {out}")
    for name, count in stats.most_common():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
