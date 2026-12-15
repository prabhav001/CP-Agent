"""Rewards for GRPO. The judge is the only source of truth."""

import collections
import re

from eval.prompting import extract_code

_FENCE = re.compile(r"^\s*```", re.M)


def reply_text(completion) -> str:
    """TRL passes chat completions as a list of messages."""
    return completion if isinstance(completion, str) else completion[-1]["content"]


def score(result: dict | None, binary: bool = False) -> float:
    """Share of hidden tests passed, or all-or-nothing. No code scores zero."""
    if result is None:
        return 0.0
    if binary:
        return float(result["verdict"] == "AC")
    return result["passed"] / result["total"]


def one_code_block(reply: str) -> bool:
    return len(_FENCE.findall(reply)) == 2 and extract_code(reply) is not None


def judge_reward_fn(pool, binary: bool = False):
    def judge_reward(completions, problem_id, log_extra=None, log_metric=None, **kwargs):
        jobs = [(pid, extract_code(reply_text(c)))
                for pid, c in zip(problem_id, completions, strict=True)]
        results = pool.judge_many(jobs)
        verdicts = ["NOCODE" if r is None else r["verdict"] for r in results]
        if log_extra:
            log_extra("verdict", verdicts)
        if log_metric:
            counts = collections.Counter(verdicts)
            for name in ("AC", "WA", "CE", "RE", "TLE", "NOCODE"):
                log_metric(f"verdict_{name}", counts[name] / len(verdicts))
        return [score(r, binary) for r in results]

    return judge_reward


def format_reward(completions, **kwargs):
    return [float(one_code_block(reply_text(c))) for c in completions]
