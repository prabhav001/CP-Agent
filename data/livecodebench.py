"""Build the held-out set from LiveCodeBench.

    python -m data.livecodebench

Reads data/raw/livecodebench/*.jsonl, writes one judge file per problem to data/problems/ and
the frozen list of problems, with file hashes, to data/manifest.jsonl.
"""

import base64
import hashlib
import io
import json
import pickle
import re
import zlib
from pathlib import Path

REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
FILES = ["test5.jsonl", "test6.jsonl"]
SPLIT_DATE = "2024-10-01"  # held-out problems are from contests on or after this date
# LiveCodeBench gives no time limits. AtCoder's usual limit is 2 s; this leaves slack.
TIME_LIMIT = 4.0

RAW = Path("data/raw/livecodebench")
PROBLEMS = Path("data/problems")
MANIFEST = Path("data/manifest.jsonl")

# The judge compares output token by token, so it cannot mark these.
_NEEDS_CHECKER = {
    "float tolerance": re.compile(r"(absolute|relative)[^.]{0,40}error", re.I),
    "several valid answers": re.compile(
        r"print(ing)? any\b|any (one )?of them|any one of (the|these|such)|"
        r"(multiple|several) (such |valid |possible )?(solutions|answers)|"
        r"any (valid |such )?(one|solution|answer) (is|will be) (accepted|considered|acceptable)",
        re.I,
    ),
}


class _StringsOnly(pickle.Unpickler):
    """Hidden tests are a pickled string. Refuse anything that could run code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def decode_private(blob: str) -> list[dict]:
    raw = zlib.decompress(base64.b64decode(blob))
    return json.loads(_StringsOnly(io.BytesIO(raw)).load())


def checker_reason(statement: str) -> str | None:
    """Why token comparison cannot judge this problem, or None if it can."""
    text = " ".join(statement.split())
    return next((name for name, pat in _NEEDS_CHECKER.items() if pat.search(text)), None)


def _stdin_tests(tests: list[dict]) -> list[dict]:
    if any(t.get("testtype") != "stdin" for t in tests):
        raise ValueError("not a stdin/stdout problem")
    return [{"input": t["input"], "output": t["output"]} for t in tests]


def convert(row: dict) -> dict:
    """One LiveCodeBench row to a judge problem file."""
    return {
        "id": row["question_id"],
        "source": f"livecodebench/{row['platform']}",
        "release_date": row["contest_date"][:10],
        "difficulty": row["difficulty"],
        "title": row["question_title"],
        "statement": row["question_content"],
        "time_limit": TIME_LIMIT,
        "tests": {
            "public": _stdin_tests(json.loads(row["public_test_cases"])),
            "hidden": _stdin_tests(decode_private(row["private_test_cases"])),
        },
    }


def is_candidate(row: dict) -> bool:
    """After the split date, and reads stdin (LeetCode problems are function calls)."""
    return row["contest_date"][:10] >= SPLIT_DATE and row["platform"] != "leetcode"


def main() -> None:
    PROBLEMS.mkdir(parents=True, exist_ok=True)
    entries, skipped = [], {}
    for name in FILES:
        with open(RAW / name, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not is_candidate(row):
                    continue
                reason = checker_reason(row["question_content"])
                if reason:
                    skipped[row["question_id"]] = reason
                    continue
                problem = convert(row)
                body = json.dumps(problem, ensure_ascii=False, sort_keys=True).encode("utf-8")
                (PROBLEMS / f"{problem['id']}.json").write_bytes(body)
                entries.append({
                    "id": problem["id"],
                    "split": "heldout",
                    "source": problem["source"],
                    "release_date": problem["release_date"],
                    "difficulty": problem["difficulty"],
                    "n_public": len(problem["tests"]["public"]),
                    "n_hidden": len(problem["tests"]["hidden"]),
                    "sha256": hashlib.sha256(body).hexdigest(),
                })

    entries.sort(key=lambda e: e["id"])
    MANIFEST.write_bytes("".join(json.dumps(e) + "\n" for e in entries).encode("utf-8"))
    print(f"{len(entries)} held-out problems written to {MANIFEST}")
    print(f"{len(skipped)} skipped (need a custom checker):")
    for pid, reason in sorted(skipped.items()):
        print(f"  {pid}: {reason}")


if __name__ == "__main__":
    main()
