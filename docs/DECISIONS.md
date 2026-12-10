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
