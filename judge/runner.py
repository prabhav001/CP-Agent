"""Compile one C++ submission and run it on a list of inputs. Runs INSIDE the sandbox.

Standard library only. It never sees expected outputs: the host does the comparison, so a
submission has nothing to cheat from.

stdin:  JSON lines. First {code, time_limit, memory_mb, output_limit, max_timeouts}, then
        one JSON string per test input, read one at a time so large test sets fit in memory.
stdout: JSON lines. First {"compile_ok": bool, "log": str}, then one per input that ran:
        {"status": "OK"|"RE"|"TLE"|"OLE", "ms": int, "stdout": str}
"""

import ctypes
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time

FLAGS = ["g++", "-std=c++17", "-O2", "-pipe"]
COMPILE_TIMEOUT = 30
WORK = "/tmp/job"
# Set by the Dockerfile. Guards kill(-1), which outside a container would kill the
# whole user session.
SANDBOXED = os.environ.get("CP_SANDBOX") == "1"


def kill_strays() -> None:
    """Kill every process the submission left behind (all but PID 1 and ourselves)."""
    if SANDBOXED:
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            pass


def idle() -> None:
    """PID 1 of a pool container: stay alive and reap orphaned processes."""
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        signal.pause()


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def compile_code(code: str) -> tuple[bool, str]:
    src = f"{WORK}/main.cpp"
    with open(src, "w", encoding="utf-8", errors="replace") as f:
        f.write(code)
    p = subprocess.Popen(
        [*FLAGS, "-o", f"{WORK}/a.out", src],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        _, err = p.communicate(timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return False, "compilation timed out"
    return p.returncode == 0, err.decode(errors="replace")[-2000:]


def run_one(data: str, time_limit: float, memory_mb: int, output_limit: int) -> dict:
    in_path, out_path = f"{WORK}/in", f"{WORK}/out"
    for path in (in_path, out_path):
        if os.path.lexists(path):
            os.remove(path)
    with open(in_path, "w", encoding="utf-8") as f:
        f.write(data)

    def limits() -> None:
        mem = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        # Deep recursion is normal in competitive programming.
        resource.setrlimit(resource.RLIMIT_STACK, (mem, mem))
        resource.setrlimit(resource.RLIMIT_FSIZE, (output_limit, output_limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with open(in_path, "rb") as stdin, open(out_path, "wb") as stdout:
        start = time.perf_counter()
        try:
            p = subprocess.Popen(
                [f"{WORK}/a.out"],
                stdin=stdin,
                stdout=stdout,
                stderr=subprocess.DEVNULL,
                preexec_fn=limits,
                start_new_session=True,
            )
        except OSError:  # e.g. static arrays larger than the memory limit
            return {"status": "RE", "ms": 0, "stdout": ""}
        timed_out = False
        try:
            p.wait(timeout=time_limit)
        except subprocess.TimeoutExpired:
            timed_out = True
        ms = int(1000 * (time.perf_counter() - start))
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    kill_strays()
    p.wait()

    try:
        with open(out_path, "rb") as f:
            raw = f.read(output_limit + 1)
    except OSError:  # the submission removed or locked its own output file
        return {"status": "RE", "ms": ms, "stdout": ""}

    if timed_out:
        status = "TLE"
    elif p.returncode == -signal.SIGXFSZ or len(raw) >= output_limit:
        status = "OLE"
    elif p.returncode != 0:
        status = "RE"
    else:
        status = "OK"
    stdout_text = raw.decode(errors="replace") if status == "OK" else ""
    return {"status": status, "ms": ms, "stdout": stdout_text}


def main() -> None:
    # Stop the submission (same user) from reading our memory or file descriptors,
    # which hold the inputs of the other tests.
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0

    job = json.loads(sys.stdin.readline())
    kill_strays()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)  # fails if a previous job left something undeletable

    ok, log = compile_code(job["code"])
    emit({"compile_ok": ok, "log": log})
    if ok:
        timeouts = 0
        for line in sys.stdin:
            data = json.loads(line)
            result = run_one(data, job["time_limit"], job["memory_mb"], job["output_limit"])
            emit(result)
            timeouts += result["status"] == "TLE"
            if timeouts >= job["max_timeouts"]:
                break  # the host counts the remaining tests as failed

    kill_strays()
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--idle"]:
        idle()
    else:
        main()
