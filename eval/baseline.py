"""Sample n solutions per problem with vLLM, judge them all, report pass@k.

    bash scripts/gpu.sh python -m eval.baseline --split heldout
    bash scripts/gpu.sh python -m eval.baseline --split train --limit 500

Results are appended to runs/baseline/<model>/<split>.jsonl after every batch, and problems
already there are skipped. To grow the training pool, run again with a larger --limit.
"""

import argparse
import collections
import json
import random
import time
from pathlib import Path

from eval.metrics import bootstrap_ci, pass_at_k
from eval.prompting import extract_code, messages

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
MANIFESTS = {"heldout": Path("data/manifest.jsonl"), "train": Path("data/train_candidates.jsonl"),
             "dev": Path("data/dev_split.jsonl"),
             "codeforces": Path("data/codeforces_manifest.jsonl")}
PROBLEMS = Path("data/problems")
POOL_BAND = (0.10, 0.60)  # training keeps problems with a solve rate in this range


def problem_order(split: str) -> list[dict]:
    """Manifest entries in a fixed order, so a larger --limit extends a smaller one."""
    entries = [json.loads(line)
               for line in MANIFESTS[split].read_text(encoding="utf-8").splitlines()]
    if split == "train":
        random.Random(0).shuffle(entries)  # a mix of sources, not file order
        entries.sort(key=_likely_difficulty)  # stable: still shuffled within each tier
    return entries


def _likely_difficulty(entry: dict) -> int:
    """Sample the problems a small model might solve first. Codeforces ratings start at 800;
    other sources have none."""
    rating = entry["difficulty"]
    if rating is None:
        return 2
    return 0 if rating <= 1000 else 1 if rating <= 1300 else 3


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def by_tag(results: list[dict], entries: list[dict]) -> dict:
    """pass@1 for each topic tag, most common first. A problem can have several tags."""
    tags = {e["id"]: e.get("tags") or [] for e in entries}
    rates = collections.defaultdict(list)
    for r in results:
        for tag in tags.get(r["id"], []):
            rates[tag].append(r["correct"] / r["n"])
    return {tag: {"problems": len(v), "pass@1": sum(v) / len(v)}
            for tag, v in sorted(rates.items(), key=lambda kv: (-len(kv[1]), kv[0]))}


def summarise(results: list[dict]) -> dict:
    n = results[0]["n"]
    out = {"problems": len(results), "samples_per_problem": n}
    for k in (1, 8):
        if k <= n:
            values = [pass_at_k(n, r["correct"], k) for r in results]
            low, high = bootstrap_ci(values)
            out[f"pass@{k}"] = {"mean": sum(values) / len(values), "ci95": [low, high]}
    groups = collections.defaultdict(list)
    for r in results:
        groups[str(r["difficulty"])].append(r["correct"] / n)
    if len(groups) <= 5:  # held-out difficulty labels; training ratings are too fine
        out["pass@1_by_difficulty"] = {d: sum(v) / len(v) for d, v in sorted(groups.items())}
    rates = [r["correct"] / n for r in results]
    out["never_solved"] = sum(x == 0 for x in rates)
    out["in_pool_band"] = sum(POOL_BAND[0] <= x <= POOL_BAND[1] for x in rates)
    out["output_tokens_per_problem"] = sum(r["output_tokens"] for r in results) / len(results)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=MANIFESTS, required=True)
    ap.add_argument("--limit", type=int, help="total problems to have results for")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", help="defaults to the pinned revision for the default model")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16, help="problems per batch")
    ap.add_argument("--pool-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="results folder name; defaults to the model's name")
    args = ap.parse_args()
    revision = args.revision or (REVISION if args.model == MODEL else None)

    run = Path("runs/baseline") / (args.name or args.model.split("/")[-1])
    run.mkdir(parents=True, exist_ok=True)
    path = run / f"{args.split}.jsonl"
    config = {"model": args.model, "revision": revision, "n": args.n,
              "temperature": args.temperature, "max_tokens": args.max_tokens}
    if args.seed:
        config["seed"] = args.seed
    config_path = run / f"{args.split}.config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit(f"{config_path} has different settings; move the old results away first")
    config_path.write_text(json.dumps(config, indent=2))

    done = {r["id"] for r in read_results(path)}
    todo = [e for e in problem_order(args.split)[: args.limit] if e["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    if todo:
        from vllm import LLM, SamplingParams

        from judge.pool import Pool
        from judge.problems import ProblemStore

        llm = LLM(model=args.model, revision=revision, max_model_len=8192,
                  gpu_memory_utilization=0.85, seed=args.seed)
        sampling = SamplingParams(n=args.n, temperature=args.temperature,
                                  max_tokens=args.max_tokens, seed=args.seed)
        store = ProblemStore(PROBLEMS)
        with Pool(size=args.pool_size, store=store) as pool:
            for start in range(0, len(todo), args.batch):
                batch = todo[start : start + args.batch]
                prompts = [messages(store.get(e["id"])["statement"]) for e in batch]
                t0 = time.perf_counter()
                outputs = llm.chat(prompts, sampling, use_tqdm=False)
                t1 = time.perf_counter()
                replies = [[o.text for o in out.outputs] for out in outputs]
                jobs = [(e["id"], extract_code(text))
                        for e, texts in zip(batch, replies, strict=True) for text in texts]
                verdicts = pool.judge_many(jobs)
                t2 = time.perf_counter()
                with open(path, "a", encoding="utf-8") as f:
                    for i, (e, out) in enumerate(zip(batch, outputs, strict=True)):
                        mine = verdicts[i * args.n : (i + 1) * args.n]
                        names = ["NOCODE" if v is None else v["verdict"] for v in mine]
                        f.write(json.dumps({
                            "id": e["id"],
                            "difficulty": e["difficulty"],
                            "n": args.n,
                            "correct": names.count("AC"),
                            "verdicts": names,
                            "output_tokens": sum(len(o.token_ids) for o in out.outputs),
                            "truncated": sum(o.finish_reason == "length" for o in out.outputs),
                            "gpu_seconds": (t1 - t0) / len(batch),
                            "replies": replies[i],
                        }) + "\n")
                print(f"{start + len(batch)}/{len(todo)}  generate {t1 - t0:.0f}s  "
                      f"judge {t2 - t1:.0f}s", flush=True)

    results = read_results(path)
    summary = summarise(results)
    topics = by_tag(results, problem_order(args.split))
    if topics:
        summary["pass@1_by_tag"] = topics
    (run / f"{args.split}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
