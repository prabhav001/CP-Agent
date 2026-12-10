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
