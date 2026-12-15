"""Score a model served by Ollama, possibly on another machine. Two stages, so that generating
(the other machine's GPU) and judging (this machine's Docker) can run at different times.

    python -m eval.ollama generate --host http://HOST:11434 --model qwen2.5-coder:32b \
        --name qwen2.5-coder-32b --split heldout --after 2024-11-12
    python -m eval.ollama judge --name qwen2.5-coder-32b --split heldout

Same prompt and sampling settings as eval.baseline, and the same result format. Both stages skip
problems they have already done.
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from eval.baseline import PROBLEMS, by_tag, problem_order, read_results, summarise
from eval.prompting import extract_code, messages

RUNS = Path("runs/baseline")
NUM_CTX = 8192  # Ollama's default of 32768 pushes a 32B model partly off the GPU


def request_body(model: str, statement: str, temperature: float, max_tokens: int,
                 seed: int) -> dict:
    return {
        "model": model,
        "messages": messages(statement),
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": NUM_CTX,
                    "seed": seed},
    }


def chat(host: str, body: dict, attempts: int = 3) -> dict:
    request = urllib.request.Request(f"{host.rstrip('/')}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        except OSError:  # covers connection errors and timeouts
            if attempt == attempts:
                raise
            time.sleep(30 * attempt)


def generate(args) -> None:
    from judge.problems import ProblemStore

    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    config = {"model": args.model, "backend": "ollama", "n": args.n,
              "temperature": args.temperature, "max_tokens": args.max_tokens, "num_ctx": NUM_CTX,
              "released_after": args.after}
    config_path = run / f"{args.split}.config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit(f"{config_path} has different settings; move the old results away first")
    config_path.write_text(json.dumps(config, indent=2))

    path = run / f"{args.split}.generations.jsonl"
    entries = problem_order(args.split)
    if args.after:
        entries = [e for e in entries if e["release_date"] > args.after]
    done = {r["id"] for r in read_results(path)}
    todo = [e for e in entries if e["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    store = ProblemStore(PROBLEMS)
    for count, e in enumerate(todo, 1):
        statement = store.get(e["id"])["statement"]
        t0 = time.perf_counter()
        # A different seed per attempt, or every attempt would be the same program.
        outputs = [chat(args.host, request_body(args.model, statement, args.temperature,
                                                args.max_tokens, seed=i))
                   for i in range(args.n)]
        seconds = time.perf_counter() - t0
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "id": e["id"],
                "difficulty": e["difficulty"],
                "replies": [o["message"]["content"] for o in outputs],
                "output_tokens": sum(o.get("eval_count", 0) for o in outputs),
                "truncated": sum(o.get("done_reason") == "length" for o in outputs),
                "gpu_seconds": seconds,
            }) + "\n")
        print(f"{count}/{len(todo)}  {e['id']}  {seconds:.0f}s", flush=True)


def result_row(generation: dict, verdicts: list[dict | None]) -> dict:
    names = ["NOCODE" if v is None else v["verdict"] for v in verdicts]
    return {**generation, "n": len(names), "correct": names.count("AC"), "verdicts": names}


def judge(args) -> None:
    from judge.pool import Pool
    from judge.problems import ProblemStore

    run = RUNS / args.name
    path = run / f"{args.split}.jsonl"
    done = {r["id"] for r in read_results(path)}
    todo = [g for g in read_results(run / f"{args.split}.generations.jsonl")
            if g["id"] not in done]
    print(f"{len(done)} judged, {len(todo)} to go", flush=True)

    with Pool(size=args.pool_size, store=ProblemStore(PROBLEMS)) as pool:
        for count, g in enumerate(todo, 1):
            verdicts = pool.judge_many([(g["id"], extract_code(text)) for text in g["replies"]])
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result_row(g, verdicts)) + "\n")
            print(f"{count}/{len(todo)}  {g['id']}", flush=True)

    results = read_results(path)
    summary = summarise(results)
    topics = by_tag(results, problem_order(args.split))
    if topics:
        summary["pass@1_by_tag"] = topics
    (run / f"{args.split}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "judge"])
    ap.add_argument("--name", required=True, help="results folder under runs/baseline/")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST"))
    ap.add_argument("--model")
    ap.add_argument("--after", help="only problems released after this date (YYYY-MM-DD)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--pool-size", type=int, default=24)
    args = ap.parse_args()
    if args.stage == "generate":
        if not (args.host and args.model):
            ap.error("generate needs --model and --host (or OLLAMA_HOST)")
        generate(args)
    else:
        judge(args)


if __name__ == "__main__":
    main()
