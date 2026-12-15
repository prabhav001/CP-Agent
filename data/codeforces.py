"""Build a second test set from recent Codeforces problems, with topic tags.

    python -m data.codeforces

Source: open-r1/codeforces. Reads data/raw/codeforces_openr1/test.parquet and the per-contest
files in generated_tests/. Writes judge files to data/problems/ and the list to
data/codeforces_manifest.jsonl.

Most official Codeforces tests are only published when short, so the longer ones here were
generated and checked against human solutions by the dataset's authors. This set is therefore
reported separately from the LiveCodeBench held-out set.
"""

import collections
import datetime as dt
import hashlib
import json
from pathlib import Path

from data.livecodebench import PROBLEMS, SPLIT_DATE, TIME_LIMIT, checker_reason

REVISION = "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
RAW = Path("data/raw/codeforces_openr1")
MANIFEST = Path("data/codeforces_manifest.jsonl")
TRAIN_MANIFEST = Path("data/train_candidates.jsonl")

MIN_HIDDEN = 5
MAX_HIDDEN = 40
MAX_TEST_CHARS = 8_000_000          # one test, input plus output
MAX_PROBLEM_CHARS = 60_000_000      # all hidden tests of one problem


def release_date(row: dict) -> str:
    return dt.datetime.fromtimestamp(row["contest_start"], dt.UTC).date().isoformat()


def statement(row: dict) -> str:
    """The parts of a Codeforces problem page, laid out like the other problem sets."""
    parts = [row["description"]]
    if row["input_format"]:
        parts.append(f"Input\n\n{row['input_format']}")
    if row["output_format"]:
        parts.append(f"Output\n\n{row['output_format']}")
    for i, example in enumerate(row["examples"], 1):
        parts.append(f"Sample Input {i}\n\n{example['input'].strip()}\n\n"
                     f"Sample Output {i}\n\n{example['output'].strip()}")
    if row["note"]:
        parts.append(f"Note\n\n{row['note']}")
    return "\n\n".join(p.strip() for p in parts)


def reject_reason(row: dict) -> str | None:
    """Why this problem cannot be used, judging by its metadata alone."""
    if release_date(row) < SPLIT_DATE:
        return "released before the split date"
    if row["interaction_format"]:
        return "interactive"
    if row["input_mode"] != "stdio":
        return "uses files"
    if row["generated_checker"] or checker_reason(statement(row)):
        return "needs a checker"
    if not row["executable"]:
        return "dataset could not run solutions on it"
    if not row["official_tests_complete"] and not row["generated_tests"]:
        return "tests are incomplete"
    if not row["examples"]:
        return "no examples"
    return None


def hidden_tests(row: dict, generated: list[dict]) -> list[dict]:
    """Official tests first, then generated ones, within the size limits.

    The examples are left out unless the official tests are complete, in which case the official
    set is used as it is.
    """
    seen = set() if row["official_tests_complete"] else {e["input"] for e in row["examples"]}
    tests, size = [], 0
    for t in [*row["official_tests"], *generated]:
        chars = len(t["input"]) + len(t["output"])
        if (t["input"] in seen or not t["output"].strip() or chars > MAX_TEST_CHARS
                or size + chars > MAX_PROBLEM_CHARS):
            continue
        seen.add(t["input"])
        tests.append({"input": t["input"], "output": t["output"]})
        size += chars
        if len(tests) == MAX_HIDDEN:
            break
    return tests


def convert(row: dict, generated: list[dict]) -> dict | None:
    """One dataset row to a judge problem file, or None if it has too few tests."""
    hidden = hidden_tests(row, generated)
    if len(hidden) < (1 if row["official_tests_complete"] else MIN_HIDDEN):
        return None
    return {
        "id": f"cf_{row['contest_id']}_{row['index']}",
        "source": "open-r1/codeforces",
        "release_date": release_date(row),
        "difficulty": row["rating"] or None,
        "tags": list(row["tags"] or []),
        "title": row["title"],
        "statement": statement(row),
        "time_limit": max(TIME_LIMIT, row["time_limit"]),
        "tests": {"public": [dict(e) for e in row["examples"]], "hidden": hidden},
    }


def generated_by_problem(contest_id: str) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    path = RAW / "generated_tests" / f"test_cases_{int(contest_id):04d}.parquet"
    groups = collections.defaultdict(list)
    if path.exists():
        # Read in small batches and keep only what can be used: some files are very large.
        sizes = collections.Counter()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for t in batch.to_pylist():
                pid = t["problem_id"]
                chars = len(t["input"]) + len(t["output"])
                if (len(groups[pid]) < MAX_HIDDEN and chars <= MAX_TEST_CHARS
                        and sizes[pid] + chars <= MAX_PROBLEM_CHARS):
                    groups[pid].append(t)
                    sizes[pid] += chars
    return groups


def training_overlap():
    """An index of every training candidate, to drop test problems that were trained on."""
    from data.dedup import HeldOutIndex

    ids = [json.loads(line)["id"]
           for line in TRAIN_MANIFEST.read_text(encoding="utf-8").splitlines()]
    return HeldOutIndex(
        [json.loads((PROBLEMS / f"{i}.json").read_text(encoding="utf-8")) for i in ids])


def main() -> None:
    import pyarrow.parquet as pq

    rows = pq.read_table(RAW / "test.parquet").to_pylist()
    stats: collections.Counter = collections.Counter()
    by_contest = collections.defaultdict(list)
    for row in rows:
        reason = reject_reason(row)
        if reason:
            stats[reason] += 1
        else:
            by_contest[row["contest_id"]].append(row)

    missing = [c for c, rs in by_contest.items() if any(r["generated_tests"] for r in rs)
               and not (RAW / "generated_tests" / f"test_cases_{int(c):04d}.parquet").exists()]
    if missing:
        raise SystemExit(f"generated tests not downloaded for contests: {', '.join(missing)}")

    index = training_overlap()
    entries = []
    for contest_id, contest_rows in sorted(by_contest.items()):
        generated = generated_by_problem(contest_id)
        for row in contest_rows:
            problem = convert(row, generated.get(row["id"], []))
            if problem is None:
                stats["too few usable tests"] += 1
                continue
            overlap = index.overlap(problem["title"], problem["statement"])
            if overlap:
                stats[f"overlaps training: {overlap}"] += 1
                continue
            body = json.dumps(problem, ensure_ascii=False, sort_keys=True).encode("utf-8")
            (PROBLEMS / f"{problem['id']}.json").write_bytes(body)
            entries.append({
                "id": problem["id"],
                "split": "codeforces",
                "source": problem["source"],
                "release_date": problem["release_date"],
                "difficulty": problem["difficulty"],
                "tags": problem["tags"],
                "n_public": len(problem["tests"]["public"]),
                "n_hidden": len(problem["tests"]["hidden"]),
                "sha256": hashlib.sha256(body).hexdigest(),
            })
        print(f"contest {contest_id}: {len(entries)} problems so far", flush=True)

    entries.sort(key=lambda e: e["id"])
    MANIFEST.write_bytes("".join(json.dumps(e) + "\n" for e in entries).encode("utf-8"))
    print(f"\n{len(entries)} problems written to {MANIFEST}")
    for name, count in stats.most_common():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
