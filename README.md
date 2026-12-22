<h1 align="center">CP Agent</h1>

<p align="center">
  <b>A 1.5B code model trained with GRPO against a sandboxed C++17 judge, then wrapped in an agent that repairs its own code from compiler and test feedback.</b><br>
  Evaluated on competitive-programming problems released after the base model's training cutoff.
</p>

<p align="center">
  <a href="https://github.com/prabhav001/CP-Agent/actions"><img alt="CI" src="https://github.com/prabhav001/CP-Agent/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue">
  <img alt="Base model" src="https://img.shields.io/badge/base-Qwen2.5--Coder--1.5B-orange">
  <img alt="Training" src="https://img.shields.io/badge/training-GRPO%20%2B%20LoRA-green">
</p>

> **Status:** judge, problem sets, baseline, GRPO runs, the binary-reward ablation and the repair agent
> are built. The no-format ablation, the final held-out scores and the agent comparison are still
> running, so those sections say "pending" instead of showing numbers. Progress is in
> [docs/PROGRESS.md](docs/PROGRESS.md), the reasons for each choice in [docs/DECISIONS.md](docs/DECISIONS.md).

## Contents

[How it works](#how-it-works) · [Results](#results) · [Baseline](#baseline) · [Agent](#the-repair-agent) · [Training](#training) · [Data and split](#base-model-and-date-split) · [Judge](#judge) · [Repository layout](#repository-layout)

## How it works

```mermaid
flowchart LR
    P[Problem statement] --> M[Qwen2.5-Coder-1.5B + LoRA]
    M -->|C++17 code| J[Sandboxed judge]
    J -->|share of hidden tests passed| R[Reward]
    R -->|GRPO update| M
    J -->|public verdict, first failing test, compiler log| A[Repair agent]
    A -->|fixed code| J
```

1. **Judge.** Docker containers with no network, a read-only filesystem and per-problem limits compile and
   run each submission. Expected outputs never enter the container.
2. **Training.** GRPO with 8 samples per problem. The reward is the share of hidden tests passed, plus 0.1
   for a well-formed answer. Training uses 396 problems that the base model solves sometimes but not always.
3. **Agent.** The model reads the judge's public feedback and rewrites its code for up to 4 turns. The
   judge exposes one MCP tool, `run_tests`, and never returns test data.

## Results

### Held-out problems (204 AtCoder, released after 2024-10-01)

First GRPO run (1,427 steps, 4.8 GPU hours on one RTX 4090), 16 samples per problem at temperature 0.8:

| Metric | Base model | After GRPO | Difference (95% bootstrap CI) |
| --- | --- | --- | --- |
| pass@1 | 8.8% | 14.4% | **+5.6** (3.2 to 8.2) |
| pass@8 | 19.4% | 21.3% | +1.9 (-0.8 to 4.7) |
| Attempts that fail to compile | 33.2% | 11.2% | |

The model became more reliable, not able to solve many more problems: pass@1 rose clearly, while the
change in pass@8 is within noise.

### Dev split (80 problems, older and similar to the training ones)

All runs share the same sampling settings. This is where the reward-design ablations are compared.

| Run | Steps | pass@1 (95% CI) | pass@8 | Never solved |
| --- | --- | --- | --- | --- |
| Base model | 0 | 25.2% (21.9 to 28.7) | 84.6% | 3 |
| First run (206 training problems) | 1,427 | 47.0% (38.5 to 55.8) | 74.9% | 13 |
| 396 problems, stopped early | 744 | 43.4% (37.0 to 50.1) | 83.2% | 10 |
| **396 problems, full run** | 3,000 | **49.4%** (40.2 to 58.6) | 68.4% | 21 |
| Ablation: binary reward | 3,000 | 47.3% (38.5 to 56.2) | 73.3% | 16 |
| Ablation: no format bonus | 3,000 | pending | pending | pending |

pass@1 goes up while pass@8 goes down. Training makes the model more consistent and less varied, so it
solves the easy problems more often and gives up some of the problems it used to solve by luck.
The binary-reward run lands inside the full run's confidence interval, so on 80 problems the data
cannot say which reward is better.

The final configuration (the full 396-problem run) was fixed before the ablation results came in
([decision 56](docs/DECISIONS.md)). Its held-out scores are pending.

Training reward, first 100 steps to last 100: 0.50 to 1.04 for the full run.

### Second test set: 212 recent Codeforces problems

No measurable change, and most of these problems are far beyond a 1.5B model:

| Metric | Base model | After GRPO | Difference (95% bootstrap CI) |
| --- | --- | --- | --- |
| pass@1 | 1.0% | 1.5% | +0.4 (-0.5 to 1.5) |
| pass@8 | 3.8% | 2.8% | -1.0 (-3.1 to 1.0) |
| Attempts that fail to compile | 38.5% | 15.7% | |

### Against a bigger model

The 156 held-out problems released after Qwen2.5-Coder-32B (4-bit, served by Ollama), first 8
samples of each model:

| Model | pass@1 (95% CI) | pass@8 (95% CI) | Easy / medium / hard pass@1 |
| --- | --- | --- | --- |
| 1.5B, before training | 9.2% (5.8 to 13.0) | 18.6% (12.8 to 25.0) | 30% / 5% / 1% |
| 1.5B, after GRPO | 14.2% (9.5 to 19.2) | 22.4% (16.0 to 28.8) | 44% / 7% / 3% |
| 32B, not trained by us | 32.9% (26.6 to 39.5) | 48.1% (40.4 to 55.8) | 89% / 33% / 5% |

Training closes a small part of the gap to a model more than 20 times larger. Hard problems stay
out of reach for every model here.

### Cost

| Run | Steps | GPU hours | Tokens trained on |
| --- | --- | --- | --- |
| First run | 1,427 | 4.8 | 27.2M |
| 396 problems, full | 3,000 | 8.6 | 56.6M |
| Binary-reward ablation | 3,000 | 9.1 | 57.2M |

Peak GPU memory was 15 GB. Everything runs on one 24 GB card.

### Agent comparison

Pending. See [The repair agent](#the-repair-agent) for the design.

## Baseline

The base model on the 204 held-out problems, 16 samples each at temperature 0.8:

| Metric | Value (95% bootstrap CI) |
| --- | --- |
| pass@1 | 8.8% (5.9 to 11.9) |
| pass@8 | 19.4% (14.3 to 24.6) |

| Difficulty | Problems | pass@1 |
| --- | --- | --- |
| Easy | 49 | 31.8% |
| Medium | 48 | 3.0% |
| Hard | 107 | 0.9% |

## The repair agent

`python -m agent.run --mode repair --turns 4 --split dev --model runs/grpo/pool396/merged --name agent-trained-repair`

| Mode | What it does |
| --- | --- |
| `repair` | Up to N turns. The model sees the problem, its last reply and the judge's public feedback (verdict, tests passed, first failing test, compiler log). It stops at the first public pass. |
| `best_of_k` | The same attempt budget with no feedback, as the control for "did feedback help, or did more attempts?" |

Rules that keep the comparison fair:

- Only public tests are shown to the model. Hidden tests run once at the end and go to the trace only.
- Both modes hand in the attempt that passed the most public tests, and both stop at the first public pass.
- Tokens are recorded, so the two can be compared at equal compute.

The final comparison runs four systems (trained and base model, each with `repair` and `best_of_k`) on the
dev and held-out sets. `python -m agent.compare --split dev A B ...` prints each system's correct rate with
a bootstrap interval, the paired difference and tokens per problem. `python -m agent.viewer` writes
`runs/agent-viewer.html` to read the traces turn by turn.

## Training

Needs an NVIDIA GPU, Linux (or WSL), a CUDA build of PyTorch and vLLM 0.35.

```
uv pip install -e ".[dev,train]"
bash scripts/gpu.sh python -m eval.baseline --split train --limit 2000   # solve rates
python -m training.pool                                                  # pool, dev split, histogram
bash scripts/gpu.sh python -m training.train --out runs/grpo/main --use-vllm
```

`scripts/pipeline.sh` runs all of these, then compares the base and trained models on the dev split.
Training has no time limit: it runs to `--max-steps` and resumes from the last checkpoint if it stops.
`scripts/ablations.sh` runs the two ablations (`--binary-reward`, `--no-format-reward`),
`scripts/final_evaluation.sh` scores the final model and the agents, and `scripts/stop.sh` stops
everything. Run a script again to resume.

## Base model and date split

| | |
| --- | --- |
| Model | [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (1.54B parameters, Apache 2.0) |
| Revision | `2e1fd397ee46e1388853d2af2c993145b0f1098a` |
| Training data cutoff | No full cutoff is published. The [technical report](https://arxiv.org/abs/2409.12186) says GitHub code was collected from repositories created before February 2024. The weights were uploaded on 2024-09-18, so nothing later can be in them. |
| Split date | Held-out problems are from contests on or after **2024-10-01**. |
| Held-out set | **204** AtCoder problems (49 easy, 48 medium, 107 hard), 2024-10 to 2025-04, from [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) revision `0fe84c3`. Frozen with file hashes in [`data/manifest.jsonl`](data/manifest.jsonl). |

### Second test set: Codeforces

**212** problems from contests on or after 2024-10-01, with topic tags, from
[open-r1/codeforces](https://huggingface.co/datasets/open-r1/codeforces) (revision `fbe3f6e`).
Listed in [`data/codeforces_manifest.jsonl`](data/codeforces_manifest.jsonl). Most of its longer
tests were generated by the dataset's authors, so it is reported separately.
Rebuild with `python -m data.codeforces`.

### Training candidates

**6,546** problems from [CodeContests](https://huggingface.co/datasets/deepmind/code_contests)
(revision `802411c`, CC BY 4.0): 4,746 Codeforces, 1,091 AtCoder, 709 Aizu. Each one has a reference
C++ solution that passes its tests in our judge, and none shares a title or near-identical statement
with the held-out set. Listed in [`data/train_candidates.jsonl`](data/train_candidates.jsonl).
Rebuild with `python -m data.codecontests` (needs Docker).

### Rebuilding the held-out set

To rebuild it, download `test5.jsonl` and `test6.jsonl` at that revision into
`data/raw/livecodebench/`, then run `python -m data.livecodebench`.

## Browsing results

`python -m eval.viewer` writes `runs/viewer.html`: each problem, the model's attempts and their
verdicts. Add `--judge all` to record which individual tests each attempt passed.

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

## Repository layout

| Path | Contents |
| --- | --- |
| `judge/` | Sandbox, container pool, MCP server, throughput bench |
| `data/` | Problem sets, manifests and split builders |
| `eval/` | pass@k metrics with bootstrap intervals, baseline runner, results viewer, report and CI regression check |
| `training/` | GRPO training, the training-pool builder |
| `agent/` | Repair loop, best-of-k control, run, compare and trace viewer |
| `scripts/` | Pipeline, ablations, final evaluation, stop |
| `docs/` | Progress log, decision log, `results.json` |
