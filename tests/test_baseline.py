"""Baseline logic that needs no GPU."""

import pytest

from eval.baseline import problem_order, summarise
from eval.prompting import extract_code, messages


def test_extract_code():
    assert extract_code("Here:\n```cpp\nint main(){}\n```\ndone") == "int main(){}\n"
    assert extract_code("```C++\nx\n```") == "x\n"
    assert extract_code("no code here") is None
    assert extract_code("```cpp\ntruncated") is None


def test_messages_contain_statement():
    assert "Add two numbers." in messages("Add two numbers.")[1]["content"]


def test_training_order_is_stable():
    first = problem_order("train")
    assert [e["id"] for e in first] == [e["id"] for e in problem_order("train")]
    assert first[0]["difficulty"] <= 1000  # easy ones come first


def test_summary():
    rows = [{"correct": c, "n": 16, "difficulty": d, "output_tokens": 100}
            for c, d in [(0, "hard"), (4, "easy"), (16, "easy")]]
    s = summarise(rows)
    assert s["pass@1"]["mean"] == pytest.approx((0 + 0.25 + 1) / 3)
    assert (s["never_solved"], s["in_pool_band"]) == (1, 1)
    assert s["pass@1_by_difficulty"] == {"easy": 0.625, "hard": 0.0}
