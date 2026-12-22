# Decisions

Newest last. Each entry: what was decided, and why.

## 2026-12-10: judge

1. **Expected outputs stay on the host.** The container receives only code and inputs, and the host
   compares. The guide's runner held the answers inside the sandbox, where a trained model could
   learn to read them.
2. **Output goes to a size-capped file.** The guide used `capture_output`, which buffers an
   unlimited amount in memory.
3. **Container limit 512 MB, submission limit 256 MB.** The guide's 256 MB container would also
   have to fit g++ and the runner. The submission's limit is an address-space rlimit; exceeding it
   shows as RE (there is no separate MLE verdict).
4. **Extra hardening:** `--ipc none`, `--cap-drop ALL`, `no-new-privileges`, stray processes killed
   after every test, and a container that misbehaves is replaced rather than reused.
5. **Stop after 3 timeouts.** Remaining tests count as failed, so one looping program cannot hold a
   sandbox for minutes. This slightly lowers partial reward for slow solutions.
6. **Docker CLI instead of the Docker Python SDK.** Piping a job into `exec` is simpler, and it is
   one dependency fewer.
7. **`MCPServer`, not `FastMCP`.** mcp 2.x renamed it; checked against the installed 2.3.0.
8. **Version 1 skips** problems needing a custom checker (floating point, multiple valid outputs).

## 2026-12-10: environment

9. **Docker Engine inside WSL Ubuntu, not Docker Desktop.** vLLM needs Linux, so the judge and
   training can run in the same place. The Linux venv is `~/venvs/cp-agent`; the Windows `.venv`
   is only for editing and host-side tests.

## 2026-12-10: base model

10. **Qwen2.5-Coder-1.5B-Instruct.** It is a code model, Apache 2.0, small enough to train with LoRA
    on the RTX 4090, and old enough that LiveCodeBench has problems released after it. SmolLM2-1.7B
    and OLMo-2-1B are also Apache 2.0, but their cards report no code benchmark and no data cutoff.
    A newer model would leave few or no later problems to test on.
11. **Split at 2024-10-01, based on the release date.** No full training cutoff is published (only
    "before February 2024" for GitHub code), so the weight upload date, 2024-09-18, is the bound
    that can be proved. This gives up some usable months in exchange for certainty.
12. **Instruct variant, not the base one.** The reward and agent both need chat prompts and a fenced
    code block in the reply.
13. **Held-out set is LiveCodeBench's stdin/stdout problems after the split: 214, all AtCoder.**
    The other 125 after the split are LeetCode function problems, which need a different harness.
    No AtCoder top-up is needed (target was about 150). No Codeforces problems fall in this window.
14. **10 of the 214 are skipped** (4 need floating-point tolerance, 6 accept several answers),
    leaving 204. Found by matching the statement wording.
15. **Hidden tests are unpickled with globals disabled.** The dataset stores them as a pickled
    string, and a plain `pickle.loads` on a downloaded file can run code.
16. **4 s time limit and 256 MB memory for every problem.** The dataset has no limits. AtCoder
    usually allows 2 s and 1024 MB, so a rare memory-hungry correct solution may be marked RE.
17. **Judge streams test inputs and allows 16 MB of output** (was 4 MB). One problem has 158 MB of
    tests and some expected outputs reach 11 MB. All tests are kept rather than trimmed.
18. **Output case must match.** A few problems accept `yes` for `Yes`; the judge does not.

## 2026-12-10: training candidates

19. **A training problem must be solvable in our judge:** one of up to 3 reference C++ solutions
    has to pass its tests. This removed 562 of 7,108 candidates (broken tests, multiple valid
    answers, or over our limits) that would otherwise give the model a wrong reward.
20. **At most 20 hidden tests per training problem**, each under 100,000 characters, sampled with a
    fixed seed. The reward runs thousands of times, so speed matters more than thoroughness here.
    The held-out set keeps all its tests.
21. **Skip statements over 4,000 characters and machine-translated ones**, to keep prompts short
    and clean.
22. **Overlap check:** same normalised title, or MinHash similarity of word 5-grams of 0.5 or more.
    5 problems were dropped, all by title. Training problems are cheap, so false positives are fine.
23. **The training pool size is not fixed.** Start with enough problems to train on and add more
    later if needed, so the solve-rate sampling must be able to continue where it stopped.
24. **The base model is not fixed either.** Qwen2.5-Coder-1.5B-Instruct is the starting point; code
    takes the model as a setting. Options to try later:

    | Option | Can GRPO-train it? | Notes |
    | --- | --- | --- |
    | Qwen2.5-Coder-0.5B | Yes | Faster experiments; runs on a free Colab or Kaggle GPU |
    | Qwen2.5-Coder-3B or 7B | Yes, with LoRA | Stronger. 7B is tight on 24 GB: smaller batches, or a rented GPU. Check each licence |
    | A newer open model | Yes, if it fits | Needs a later split date and a new held-out set |
    | Larger models on a rented cloud GPU | Yes | Costs money; same code |
    | Hosted API models (Claude and others) | No | Useful as a comparison point for the agent in Step 4, through the MCP judge |

    After changing the model, redo what depends on it: check the split date against its training
    cutoff, rerun the baseline, and rebuild the training pool (solve rates differ per model).

## 2026-12-10: baseline

25. **vLLM 0.35.0 with torch 2.14.0+cu132, in WSL.**
26. **Run GPU code through `scripts/gpu.sh`.** WSL on this PC also has a native Linux NVIDIA driver
    (580) installed, which shadows the Windows driver's JIT compiler library and makes PyTorch
    segfault. The script changes the library search order; nothing was uninstalled.
27. **Sample easy training problems first** (Codeforces rating up to 1300, then unrated, then the
    rest). A random sample of 16 was mostly rated 1600+ and the model solved none of them.
28. **Prompt:** the statement plus a request for one `cpp` code block; 16 samples at temperature
    0.8, at most 1024 new tokens.

## 2026-12-11: GRPO training

29. **TRL 1.20.0 with `use_vllm=True`.** In a 3-step test, vLLM generation took about 10 s per step
    against about 45 s with plain transformers. Peak PyTorch memory was 13.9 GB.
30. **Reward is the share of hidden tests passed, plus 0.1 for exactly one code block.** Binary
    reward and no format reward are flags, for the ablations.
31. **8 attempts per problem, 4 problems per optimiser step**, up to 1024 new tokens, LoRA rank 16
    on all linear layers.
32. **Learning rate 5e-6, constant.** TRL's default is 1e-6; LoRA on a small model can take a bit
    more. Constant because the run stops on wall-clock time, not a fixed step count.
33. **Dev split: about one in six pool problems, chosen by a hash of the ID.** It stays the same as
    the pool grows. The base model is re-sampled on it with a new seed, because the rates used to
    select the pool are biased towards the 10-60% band.
34. **The held-out set is not used during Step 3.** Before/after comparisons use the dev split, so
    the held-out set is only touched for final configurations.
35. **First pool: sample 2,000 candidates.** Smaller than the guide's 1,000 to 3,000 pool problems;
    it can grow later.

## 2026-12-11: Codeforces test set

36. **Add recent Codeforces problems as a second test set**, for more topics (they have tags) and a
    second site. Source: [open-r1/codeforces](https://huggingface.co/datasets/open-r1/codeforces),
    test split, contests from 2024-10-01. LiveCodeBench stays the headline set.
37. **Reported separately, because its tests are weaker.** Codeforces only publishes short tests, so
    most longer ones were generated by the dataset's authors and checked against human solutions.
38. **Skipped:** interactive problems, problems needing a custom checker (their checkers are
    model-written Python, which we do not run), ones the authors could not run solutions on, and
    ones that match a training candidate by title or text.
39. **At most 40 hidden tests per problem**, up to 8 MB each and 60 MB per problem. A 2 MB
    cap would have dropped 57 problems whose generated tests are all large. Time limit is
    the problem's own or 4 s, whichever is larger. Memory stays at 256 MB, so a correct solution to
    a problem that allows more could be marked RE.

## 2026-12-11: main run results

40. **The held-out set was scored once for the main run**, after training had finished. It was not
    used to choose any setting. Ablations are compared on the dev split only.
41. **The 206-problem pool is too small for a 5-hour run; grow it before the ablations.** By the last
    eighth of training the model passed 84% of training attempts but 54% on dev, 62% of groups had
    identical rewards (the guide says to stay under about half) and entropy fell from 0.15 to 0.03.
    pass@8 did not move beyond noise and attempts became less varied (15.8 to 12.2 distinct programs
    out of 16 on dev).
42. **No reward hacking found.** In the first and last 100 steps, 1 and 0 of 3,200 completions scored
    without reading input. All 344 accepted dev solutions read their input, and no dev problem
    resembles a training problem (MinHash and title). This was an automated search for those
    patterns, so it does not rule out every kind.
43. **Codeforces stays a secondary set; it is too hard to measure progress at this model size.** The
    base model gets 1.0% pass@1 and the trained one 1.5% (difference +0.4, 95% CI -0.5 to 1.5), and
    84 of the 212 problems are rated above 2000, where neither solves any. On the 46 problems rated
    1000 or below, pass@1 went from 3.9% to 6.4%, too few to draw a conclusion.

## 2026-12-11: more data and bigger models

44. **Sample all remaining training candidates** with the 1.5B model. The first pool is kept in
    `runs/grpo/main/pool/`. A bigger model needs its own pool, because the 10-60% band depends on
    which model is sampling; the candidates themselves are shared.
45. **Next model to train: Qwen2.5-Coder-7B-Instruct.** Apache 2.0 (the 3B has a research-only
    licence) and released with the 1.5B, so the same split date should hold; check this before use.
    Whether LoRA GRPO fits in 24 GB is still to be tested.
46. **A second PC with an RTX 5090 serves Ollama on the local network; use it for inference only**
    (Ollama does not train). Model: `qwen2.5-coder:32b` (digest `b92d6a0bd47e`, Q4_K_M), as a
    reference point and later in the agent. Set `num_ctx` to 8192: at the default 32768 the model
    spills out of GPU memory (18 tokens/s against 72). It was released after the split date, so
    compare it only on problems from after its release. The other models on that server are
    modified copies and are not used.
47. **Report a comparison across models, all scored on the same problems:** the 1.5B and 7B before
    and after GRPO, and the 32B without further training. Because of the 32B's release date, the
    comparison table uses only held-out problems published after it.
48. **Training on the 5090 PC (32 GB) is an option if the 7B does not fit on the 4090, or to try a
    14B.** It needs the same Linux setup there and the owner's go-ahead.
49. **The 32B gets 8 samples per problem, not 16**, to halve its run time; pass@1 and pass@8 are
    still defined. It uses the same prompt, temperature and token limit, on the 156 held-out
    problems released after 2024-11-12. Caveats for the table: it runs as a 4-bit quantised model
    under Ollama, while the others run in full precision under vLLM.
50. **The pool after sampling every candidate is 396 training and 80 dev problems**, up from 206 and
    40, still below the guide's 1,000. The earlier before/after dev numbers are on the first 40, so
    the next run needs a fresh base-model score on all 80.
51. **Second run on the 396-problem pool.** (Superseded by decision 53: it was first given a
    3-hour limit, which was a mistake.) The pool is about twice as large, so a full run should
    avoid the saturation seen in decision 41. Saved checkpoints every 50 steps allow an earlier stop. Results go to
    `runs/grpo/pool396`; the first run is kept. The old model is also scored on all 80 dev
    problems so the two runs compare on the same set.
52. **32B results, compared on the first 8 samples of every model** (156 problems): pass@1 32.9%
    (95% CI 26.6 to 39.5), against 9.2% for the 1.5B and 14.2% for the trained 1.5B. Easy 89%,
    medium 33%, hard 5%. Its answers hit the 1,024-token limit in 64 of 1,248 attempts because it
    explains before the code, so its score is slightly understated. It is 4-bit quantised.
53. **No wall-clock limit on training.** Decision 51 originally set `--hours 3` on the second run;
    nobody asked for a time limit. It stopped the run at step 744 of 3,000 (dev pass@1 43.4%, not
    comparable with the first run's 1,427 steps) and the reward was still rising. The `--hours`
    option and the callback behind it are removed; runs now end at `--max-steps`. The run is
    continued from checkpoint 700 (its optimiser state is saved and the learning rate is constant,
    so this equals one uninterrupted run), and scored as `grpo-pool396-full-dev`. The step-744
    result stays in `runs/baseline/grpo-pool396-dev` for reference.
54. **The two ablations are reward changes, run to the full 3,000 steps with no time limit.** Binary
    reward (decision 30) and no format reward, each against the full pool396 run (dev pass@1 49.4%)
    with everything else the same. They run one after the other because the GPU fits one run.
    Compared on the dev split only (decision 40).
55. **Agent design.** One attempt per turn: the model writes a program, the judge runs the
    public tests through the MCP tool, and the model gets back the verdict, the number of public
    tests passed, the number of the first failing test and the compile log. No test input or
    output is ever returned (the MCP tool already guarantees that). Each turn shows the model the
    problem, its last reply and the feedback on it, not the whole history, because the window is
    8k tokens. It stops at the first program passing every public test, or after N turns. The
    program handed in is the one passing the most public tests (latest among ties); hidden tests
    run once on it and the result goes only to the trace. Best-of-k uses the same N attempts from
    the original prompt with no feedback and the same public-test selection, so the two differ
    only in feedback. Tokens generated are recorded for the equal-compute comparison.
56. **The final configuration is the full pool396 run, fixed before the ablation results.** It is
    the reference both ablations change one thing from, so picking it afterwards could not depend on
    how the ablations turned out. Its held-out score is taken once (the first run's was taken earlier,
    decision 40). The agent comparison uses four systems on the dev split and then once on the
    held-out set: the base and the trained 1.5B, each as the repair agent and as best-of-k with
    the same 4 attempts. That separates what training adds from what feedback adds. The 7B model is
    scored before any training as a larger reference; a 7B GRPO run does not fit on one 24 GB card
    with the settings used here (bf16 weights alone are 15 GB, and vLLM needs room beside them).
