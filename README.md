# CP Agent

Train a small open code model with GRPO, using a sandboxed C++17 judge as the reward, then wrap it
in an agent that repairs its own code from compiler and test feedback. Evaluated on
competitive-programming problems released after the base model's training cutoff.

Status: Step 1 (the judge) passes its tests locally; CI not yet run. See [docs/PROGRESS.md](docs/PROGRESS.md) and
[docs/DECISIONS.md](docs/DECISIONS.md).

## Judge

Needs Docker with a Linux engine.

```
uv venv --python 3.11
uv pip install -e ".[dev]"
docker build -t cp-judge judge
uv run --no-project pytest
uv run --no-project python -m judge.bench
```

MCP server (stdio): `python -m judge.mcp_server`, with `CP_PROBLEMS` pointing at a directory of
problem files (format in `judge/problems.py`).

### Throughput

Measured with `python -m judge.bench --jobs 200` (10 tests per submission, including compilation)
on Docker 29.1.3 in WSL2, 32 logical cores, 2026-12-10:

| Pool size | Submissions per minute |
| --- | --- |
| 8 | 473 |
| 16 | 682 |
| 24 | 822 |

### Sandbox

No network, no shared memory, read-only root filesystem, 128 MB `tmpfs`, 1 CPU, 512 MB per
container, 64 processes, all capabilities dropped, non-root user, 4 MB output cap, per-problem
memory limit on the submission. Expected outputs never enter the container.
