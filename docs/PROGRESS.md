# Progress

Build guide: https://claude.ai/artifact/3mzAiHFoD1vkMB9be7ZNfB

## Step 1: the judge (done)

1. [x] Runner: compile once, run every test, verdicts AC / WA / RE / TLE / OLE / CE
2. [x] Warm container pool with sandbox limits
3. [x] MCP server (mcp 2.3.0)
4. [x] Host-side tests (12 pass)
5. [x] Runner smoke test in WSL without a container: all six verdicts correct (2026-12-10)
6. [x] Install Docker on the GPU PC (Docker 29.1.3 inside WSL Ubuntu, user `prabhav`)
7. [x] Build the image; all 28 tests pass, including the 16 sandbox tests (2026-12-10)
8. [x] Record throughput in the README: 822 submissions/minute at pool size 24
9. [x] CI green on GitHub (2026-12-10, commit `5e1989e`)

## Step 2: problems, split and baseline (done)

1. [x] Pick the base model; write its ID and training cutoff in the README (before any download)
       Qwen2.5-Coder-1.5B-Instruct, split date 2024-10-01 (2026-12-10)
2. [x] Check LiveCodeBench and CodeContests field names and release dates against the real datasets
       - [x] LiveCodeBench: 214 usable held-out problems (2026-12-10). Fields: `question_id`,
             `contest_date`, `platform`, `difficulty`, `question_content`, `public_test_cases`,
             `private_test_cases` (compressed). Files `test5.jsonl`, `test6.jsonl` in
             `data/raw/livecodebench/`
       - [x] CodeContests: fields and language codes match the dataset card
3. [x] Loaders, release-date split, frozen `data/manifest.jsonl`
       - [x] Held-out: 204 problems; two hand-written solutions get AC on real hidden tests
             (2026-12-10)
       - [x] Training candidates: 6,546 verified CodeContests problems (2026-12-10)
4. [x] Decontamination checks
       - [x] Test that every held-out release date is after the split
       - [x] MinHash and title overlap with training problems (5 dropped)
5. [x] Baseline on held-out: pass@1 8.8% (95% CI 5.9-11.9), pass@8 19.4% (14.3-24.6)
       (2026-12-11)
6. [x] Training pool (10-60% solve rate) and its histogram: 206 training and 40 dev problems from
       2,009 sampled candidates (2026-12-11), `docs/figures/train_solve_rate.png`

Extra, not in the build guide:

- [x] Codeforces test set: 212 recent problems with topic tags (2026-12-11)
- [x] Score the base and trained models on it: pass@1 1.0% to 1.5%, within noise (2026-12-11)
- [x] 32B comparison on the 156 held-out problems after 2024-11-12, via Ollama (`eval/ollama.py`):
      pass@1 32.9% against 9.2% (1.5B) and 14.2% (1.5B after GRPO) (2026-12-15)
- [ ] 7B: baseline, then GRPO
- [x] Results viewer (`python -m eval.viewer`): problems, the model's code and test-by-test results

## Step 3: GRPO training (in progress)

1. [x] Verify TRL APIs against the installed version (1.20.0)
2. [x] Reward functions and trainer; 3-step test passes with and without vLLM (2026-12-11)
3. [x] Main run: 1,427 steps in 5 hours, peak 14.9 GB, curves in MLflow (2026-12-11)
4. [x] Dev-split pass@1 before and after: 24.2% to 53.8% (difference +29.5, 95% CI 18.8 to 39.8)
       - [x] Held-out, once for this configuration: 8.8% to 14.4% (+5.6, 95% CI 3.2 to 8.2)
5. [x] Second main run on the 396-problem pool, full 3,000 steps, no time limit (`runs/grpo/pool396`)
       - [x] First attempt stopped by an accidental 3-hour limit at step 744: dev pass@1 43.4%
             (base 25.2%), kept as `grpo-pool396-dev`
       - [x] Continued to step 3,000 (2026-12-16, 6.2 hours for the continued part, 3 hours before it), scored as
             `grpo-pool396-full-dev`: dev pass@1 49.4% (95% CI 40.2 to 58.6), pass@8 68.4%
6. [ ] Two ablations, each the pool396 run with one change, 3,000 steps, scored on dev
       (started 2026-12-16, `scripts/ablations.sh`, one after the other)
       - [x] Binary reward (all tests passed or nothing): `runs/grpo/binary`, 3,000 steps, dev
             pass@1 47.3% (95% CI 38.5 to 56.2), against 49.4% for the full-reward run
       - [ ] No format reward: `runs/grpo/no-format` (stopped at step 290 when WSL restarted on
             2026-12-17; resumed from checkpoint 250 on 2026-12-22)
       - [x] Grow the pool: all 6,546 candidates sampled, 396 training and 80 dev problems
             (2026-12-11)
7. [x] Reward hacking check: none found (see decision 42)

## Step 4: repair agent and LLMOps

1. [ ] Agent loop over the MCP judge
       - [x] Loop, best-of-k baseline and MCP client: `agent/loop.py`, 6 tests with a fake model
             and an in-process judge (2026-12-16)
       - [x] Runner over a split, model served by Ollama: `agent/run.py`
       - [ ] First real run through Docker and a model (waits for the GPU and sandbox)
       - [ ] Local model backend (vLLM or the merged 1.5B) once the GPU is free
2. [ ] Equal-compute comparison with best-of-k
       - [x] Comparison script with paired difference and tokens per run: `agent/compare.py`
       - [ ] Runs of the agent and best-of-k on the dev split (need Docker and a model)
3. [ ] Traces, viewer, CI evaluation, cost tracking
       - [x] Traces are saved per problem by `agent/run.py`; trace viewer: `python -m agent.viewer`
             (attempts, verdicts, the feedback the model saw, hidden result; 3 tests)
       - [ ] CI evaluation, cost tracking

## Step 5: final evaluation and write-up

1. [ ] Held-out evaluation, once per final configuration
2. [ ] README, demo video
