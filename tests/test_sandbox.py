"""End-to-end judge tests against the real container image.

Build it first: docker build -t cp-judge judge
"""

import os
import shutil
import subprocess

import pytest

from judge.pool import IMAGE, Pool


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE],
                          capture_output=True).returncode == 0


# CI sets CP_REQUIRE_DOCKER so these can never be skipped there by accident.
pytestmark = pytest.mark.skipif(
    not _image_available() and not os.environ.get("CP_REQUIRE_DOCKER"),
    reason=f"Docker or the {IMAGE} image is not available",
)

TESTS = [{"input": "1 2\n", "output": "3\n"}, {"input": "5 7\n", "output": "12\n"}]


def prog(body: str, headers: str = "") -> str:
    return f"#include <bits/stdc++.h>\n{headers}\nusing namespace std;\nint main(){{{body}}}\n"


CORRECT = prog("long long a,b; cin>>a>>b; cout<<a+b<<endl;")


@pytest.fixture(scope="module")
def pool():
    with Pool(size=2) as p:
        yield p


@pytest.mark.parametrize("code, verdict", [
    (CORRECT, "AC"),
    (prog("int a,b; cin>>a>>b; cout<<a-b;"), "WA"),
    (prog("return 1;"), "RE"),
    (prog("volatile int* p = nullptr; *p = 1;"), "RE"),
    (prog("volatile int x = 0; while(true) x++;"), "TLE"),
    ("int main( {", "CE"),
], ids=["correct", "wrong", "exit-code", "segfault", "loop", "syntax"])
def test_verdicts(pool, code, verdict):
    assert pool.judge_tests(code, TESTS, time_limit=1.0)["verdict"] == verdict


def test_deep_recursion_is_allowed(pool):
    code = ("#include <cstdio>\nint f(int n){volatile char b[64]; b[0]=1;"
            " return n? f(n-1)+b[0] : 0;}\nint main(){printf(\"%d\\n\", f(500000));}\n")
    tests = [{"input": "", "output": "500000"}]
    assert pool.judge_tests(code, tests)["verdict"] == "AC"


def test_large_test_set(pool):
    # 300 MB of input in total: more than half the container, so it must be streamed.
    big = "x" * (10 * 2**20)
    code = prog("string s; cin>>s; cout<<s.size();")
    tests = [{"input": big, "output": str(len(big))}] * 30
    assert pool.judge_tests(code, tests)["passed"] == 30


def test_memory_limit(pool):
    code = prog("vector<char> v(600u*1024*1024, 1); cout<<(int)v[12345];")
    assert pool.judge_tests(code, TESTS, memory_mb=256)["verdict"] == "RE"


NET_HEADERS = "#include <sys/socket.h>\n#include <netinet/in.h>\n#include <arpa/inet.h>"
HOSTILE = {
    # Prints the right answer only if the connection fails, so AC proves no network.
    "network": prog(
        "int s=socket(AF_INET,SOCK_STREAM,0); sockaddr_in d{}; d.sin_family=AF_INET;"
        "d.sin_port=htons(53); inet_pton(AF_INET,\"1.1.1.1\",&d.sin_addr);"
        "if(connect(s,(sockaddr*)&d,sizeof d)==0) return 1;"
        "long long a,b; cin>>a>>b; cout<<a+b;", NET_HEADERS),
    "read-only-root": prog(
        "if(fopen(\"/opt/x\",\"w\")||fopen(\"/x\",\"w\")) return 1;"
        "long long a,b; cin>>a>>b; cout<<a+b;"),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_isolation(pool, name):
    assert pool.judge_tests(HOSTILE[name], TESTS)["verdict"] == "AC"


@pytest.mark.parametrize("code", [
    prog("while(true) fork();", "#include <unistd.h>"),
    # A detached child that outlives its parent.
    prog("if(fork()==0){setsid(); while(true) pause();}", "#include <unistd.h>"),
    # 1 GB of output.
    prog("string s(1<<20,'a'); for(int i=0;i<1024;i++) cout<<s;"),
    # Try to kill everything, including the runner.
    prog("kill(-1, 9);", "#include <signal.h>"),
    # Fill the tmpfs.
    prog("FILE* f=fopen(\"/tmp/junk\",\"w\"); string s(1<<20,'a');"
         "for(int i=0;i<300;i++) fwrite(s.data(),1,s.size(),f);"),
], ids=["fork-bomb", "orphan", "output-flood", "kill-all", "disk-fill"])
def test_hostile_program_is_contained(pool, code):
    assert pool.judge_tests(code, TESTS, time_limit=1.0)["verdict"] != "AC"
    # The pool still works afterwards, on every container.
    for _ in range(pool.size):
        assert pool.judge_tests(CORRECT, TESTS)["verdict"] == "AC"


def test_same_verdict_20_times(pool):
    verdicts = {pool.judge_tests(CORRECT, TESTS)["verdict"] for _ in range(20)}
    assert verdicts == {"AC"}
