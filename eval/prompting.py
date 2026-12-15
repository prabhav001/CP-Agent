"""The prompt and code extraction, shared by the baseline, training and the agent."""

import re

SYSTEM = "You are an expert competitive programmer."
INSTRUCTION = (
    "Write a C++17 program that solves the problem, reading standard input and writing "
    "standard output. Reply with the complete program in a single ```cpp code block."
)
_CODE = re.compile(r"```(?:cpp|c\+\+)?\s*\n(.*?)```", re.S | re.I)


def messages(statement: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{statement.strip()}\n\n{INSTRUCTION}"},
    ]


def extract_code(reply: str) -> str | None:
    """The first fenced C++ block, or None."""
    m = _CODE.search(reply)
    return m.group(1) if m else None
