"""Throughput benchmark. Run with: python -m judge.bench [--pool-size N] [--jobs N]"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from judge.pool import Pool

CODE = """#include <bits/stdc++.h>
using namespace std;
int main(){ int n; cin>>n; vector<long long> v(n); for(auto& x:v) cin>>x;
 sort(v.begin(),v.end()); cout<<accumulate(v.begin(),v.end(),0LL)<<endl; }
"""
N = 1000
TEST = {"input": f"{N}\n" + " ".join(map(str, range(N))) + "\n", "output": str(N * (N - 1) // 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-size", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=200)
    ap.add_argument("--tests", type=int, default=10)
    args = ap.parse_args()

    with Pool(size=args.pool_size) as pool:
        start = time.perf_counter()
        with ThreadPoolExecutor(pool.size) as ex:
            results = list(ex.map(lambda _: pool.judge_tests(CODE, [TEST] * args.tests),
                                  range(args.jobs)))
        secs = time.perf_counter() - start

    accepted = sum(r["verdict"] == "AC" for r in results)
    print(f"pool={pool.size} jobs={args.jobs} tests/job={args.tests} accepted={accepted}")
    print(f"{60 * args.jobs / secs:.0f} submissions/minute")


if __name__ == "__main__":
    main()
