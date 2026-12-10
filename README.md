# CP Agent

Train a small open code model with GRPO, using a sandboxed C++17 judge as the reward, then wrap it
in an agent that repairs its own code from compiler and test feedback. Evaluated on
competitive-programming problems released after the base model's training cutoff.

Status: Step 1 (the judge) is done; CI passes. See [docs/PROGRESS.md](docs/PROGRESS.md) and
[docs/DECISIONS.md](docs/DECISIONS.md).

## Base model and date split

| | |
| --- | --- |
| Model | [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (1.54B parameters, Apache 2.0) |
| Revision | `2e1fd397ee46e1388853d2af2c993145b0f1098a` |
| Training data cutoff | No full cutoff is published. The [technical report](https://arxiv.org/abs/2409.12186) says GitHub code was collected from repositories created before February 2024. The weights were uploaded on 2024-09-18, so nothing later can be in them. |
| Split date | Held-out problems are from contests on or after **2024-10-01**. |
| Held-out set | **204** AtCoder problems (49 easy, 48 medium, 107 hard), 2024-10 to 2025-04, from [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) revision `0fe84c3`. Frozen with file hashes in [`data/manifest.jsonl`](data/manifest.jsonl). |

### Training candidates

**6,546** problems from [CodeContests](https://huggingface.co/datasets/deepmind/code_contests)
(revision `802411c`, CC BY 4.0): 4,746 Codeforces, 1,091 AtCoder, 709 Aizu. Each one has a reference
C++ solution that passes its tests in our judge, and none shares a title or near-identical statement
with the held-out set. Listed in [`data/train_candidates.jsonl`](data/train_candidates.jsonl).
Rebuild with `python -m data.codecontests` (needs Docker).

### Rebuilding the held-out set

To rebuild it, download `test5.jsonl` and `test6.jsonl` at that revision into
`data/raw/livecodebench/`, then run `python -m data.livecodebench`.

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
container, 64 processes, all capabilities dropped, non-root user, 16 MB output cap, per-problem
memory limit on the submission. Expected outputs never enter the container.
