"""Run the agent, or best-of-k, over a split and save one trace per problem.

    python -m agent.run --mode repair --turns 4 --host http://HOST:11434 --model qwen2.5-coder:32b \
        --name agent-32b --split dev --limit 20

The model is served by Ollama (possibly on another machine); the judge runs here through MCP.
Resumes: problems that already have a trace are skipped. Traces go to runs/agent/<name>/.
"""

import argparse
import asyncio
import json
from pathlib import Path

from agent.loop import McpJudge, Reply, best_of_k, repair
from eval.baseline import MANIFESTS, PROBLEMS, problem_order, read_results
from eval.ollama import NUM_CTX, chat

RUNS = Path("runs/agent")


def ollama_generate(host: str, model: str, temperature: float, max_tokens: int):
    calls = 0

    def generate(msgs: list[dict]) -> Reply:
        nonlocal calls
        calls += 1  # a new seed per call: the same prompt must not give the same program
        out = chat(host, {"model": model, "messages": msgs, "stream": False, "keep_alive": "10m",
                          "options": {"temperature": temperature, "num_predict": max_tokens,
                                      "num_ctx": NUM_CTX, "seed": calls}})
        return Reply(out["message"]["content"], out.get("eval_count", 0))

    return generate


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["repair", "best_of_k"], required=True)
    ap.add_argument("--turns", type=int, default=4, help="attempts per problem (k for best_of_k)")
    ap.add_argument("--host", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=MANIFESTS, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name", required=True)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--pool-size", type=int, default=4)
    args = ap.parse_args()

    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ("limit", "pool_size")}
    config_path = run / f"{args.split}.config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit(f"{config_path} has different settings; move the old results away first")
    config_path.write_text(json.dumps(config, indent=2))

    path = run / f"{args.split}.traces.jsonl"
    done = {r["id"] for r in read_results(path)}
    todo = [e for e in problem_order(args.split)[: args.limit] if e["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    from judge.problems import ProblemStore

    store = ProblemStore(PROBLEMS)
    generate = ollama_generate(args.host, args.model, args.temperature, args.max_tokens)
    solve = repair if args.mode == "repair" else best_of_k
    async with McpJudge(pool_size=args.pool_size, problems=str(PROBLEMS)) as judge:
        for count, e in enumerate(todo, 1):
            trace = await solve(e["id"], store.get(e["id"])["statement"], generate, judge,
                                args.turns)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({**trace, "difficulty": e["difficulty"]}) + "\n")
            print(f"{count}/{len(todo)}  {e['id']}  {'AC' if trace['correct'] else 'fail'}  "
                  f"{trace['tokens']} tokens", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
