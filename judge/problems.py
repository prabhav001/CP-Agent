"""Load problem tests from disk: one <problem_id>.json file per problem.

{"id": str, "time_limit": float, "tests": {"public": [...], "hidden": [...]}}
where each test is {"input": str, "output": str}.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

_SAFE_ID = re.compile(r"[A-Za-z0-9_\-]+")


class ProblemStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.get = lru_cache(maxsize=4096)(self._load)

    def _load(self, problem_id: str) -> dict:
        # The ID can come from an MCP client, so it must not be able to leave root.
        if not _SAFE_ID.fullmatch(problem_id):
            raise ValueError(f"invalid problem id: {problem_id!r}")
        path = self.root / f"{problem_id}.json"
        if not path.is_file():
            raise KeyError(f"unknown problem id: {problem_id}")
        return json.loads(path.read_text(encoding="utf-8"))
