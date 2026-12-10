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

## Step 2: problems, split and baseline (in progress)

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
5. [ ] Baseline pass@1 and pass@8 with bootstrap CIs
6. [ ] Training pool (10-60% solve rate) and its histogram

## Step 3: GRPO training

1. [ ] Verify TRL APIs against the installed version
2. [ ] Reward functions and trainer
3. [ ] Main run and two ablations

## Step 4: repair agent and LLMOps

1. [ ] Agent loop over the MCP judge
2. [ ] Equal-compute comparison with best-of-k
3. [ ] Traces, viewer, CI evaluation, cost tracking

## Step 5: final evaluation and write-up

1. [ ] Held-out evaluation, once per final configuration
2. [ ] README, demo video
