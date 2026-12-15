"""A warm pool of locked-down sandbox containers, driven through the Docker CLI."""

import atexit
import json
import os
import queue
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor

from judge.problems import ProblemStore
from judge.verdict import score

IMAGE = "cp-judge:latest"
OUTPUT_LIMIT = 16 * 1024 * 1024

SANDBOX_FLAGS = [
    "--network", "none",
    "--ipc", "none",  # no /dev/shm, which would persist between jobs
    # Container-wide limit, shared by compiler, runner and tmpfs. The per-problem
    # memory limit is applied to the submission itself with an rlimit.
    "--memory", "512m",
    "--memory-swap", "512m",
    "--cpus", "1",
    "--pids-limit", "64",
    "--read-only",
    "--tmpfs", "/tmp:rw,exec,nosuid,size=128m,mode=1777",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--user", "10001",
]


class SandboxError(RuntimeError):
    """The sandbox itself is broken (Docker down, image missing)."""


def _docker(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kwargs)


class Pool:
    def __init__(self, size: int | None = None, store: ProblemStore | None = None,
                 image: str = IMAGE):
        self.size = size or max(1, (os.cpu_count() or 2) // 2)
        self.store = store
        self.image = image
        self._free: queue.Queue[str] = queue.Queue()
        self._live: set[str] = set()
        atexit.register(self.close)
        for _ in range(self.size):
            self._free.put(self._start())

    def _start(self) -> str:
        name = f"cp-judge-{uuid.uuid4().hex[:12]}"
        r = _docker("run", "-d", "--rm", "--name", name, "--label", "cp-judge",
                    *SANDBOX_FLAGS, self.image)
        if r.returncode != 0:
            raise SandboxError(f"could not start sandbox: {r.stderr.strip()}")
        self._live.add(name)
        return name

    def _remove(self, name: str) -> None:
        _docker("rm", "-f", name)
        self._live.discard(name)

    def close(self) -> None:
        for name in list(self._live):
            self._remove(name)

    def __enter__(self) -> "Pool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def judge_tests(self, code: str, tests: list[dict], time_limit: float = 2.0,
                    memory_mb: int = 256, max_timeouts: int = 3, detail: bool = False) -> dict:
        """Judge one submission against explicit tests."""
        if not tests:
            raise ValueError("a problem needs at least one test")
        header = {
            "code": code,
            "time_limit": time_limit,
            "memory_mb": memory_mb,
            "output_limit": OUTPUT_LIMIT,
            "max_timeouts": max_timeouts,
        }
        job = "".join(json.dumps(x) + "\n" for x in [header, *(t["input"] for t in tests)])
        deadline = 60 + (time_limit + 1) * min(len(tests), 100)
        name = self._free.get()
        healthy = False
        try:
            try:
                r = _docker("exec", "-i", name, "python3", "-I", "/opt/runner.py",
                            input=job, timeout=deadline)
                if r.returncode == 0:
                    result = score(r.stdout, tests, detail)
                    healthy = True
                    return result
            except (subprocess.TimeoutExpired, ValueError):
                pass
            # The submission broke its own run (killed the runner, filled /tmp, ...).
            return {"verdict": "RE", "passed": 0, "total": len(tests), "first_fail": None,
                    "log": "sandbox terminated"}
        finally:
            if not healthy:
                # Never reuse a container in an unknown state. If Docker itself is
                # broken, _start raises SandboxError rather than scoring zeros.
                self._remove(name)
                name = self._start()
            self._free.put(name)

    def judge(self, problem_id: str, code: str, tests: str = "hidden") -> dict:
        """Judge one submission against a stored problem's public or hidden tests."""
        if self.store is None:
            raise ValueError("this pool has no problem store")
        problem = self.store.get(problem_id)
        return self.judge_tests(code, problem["tests"][tests],
                                time_limit=problem.get("time_limit", 2.0))

    def judge_many(self, jobs: list[tuple[str, str | None]],
                   tests: str = "hidden") -> list[dict | None]:
        """Judge (problem_id, code) pairs in parallel. A job with no code gives None."""
        def one(job):
            problem_id, code = job
            return None if code is None else self.judge(problem_id, code, tests)

        with ThreadPoolExecutor(self.size) as ex:
            return list(ex.map(one, jobs))
