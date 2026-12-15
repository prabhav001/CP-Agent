from training.pool import is_dev, split_pool
from training.rewards import format_reward, judge_reward_fn, one_code_block, score

GOOD = "Here:\n```cpp\nint main(){}\n```"


def chat(text):
    return [{"role": "assistant", "content": text}]


def test_partial_and_binary_scores():
    result = {"verdict": "WA", "passed": 3, "total": 4}
    assert score(result) == 0.75
    assert score(result, binary=True) == 0.0
    assert score({"verdict": "AC", "passed": 4, "total": 4}, binary=True) == 1.0
    assert score(None) == 0.0


def test_format_reward_needs_exactly_one_block():
    assert one_code_block(GOOD)
    assert not one_code_block("int main(){}")
    assert not one_code_block(GOOD + "\n" + GOOD)
    assert format_reward([chat(GOOD), chat("no code")]) == [1.0, 0.0]


def test_judge_reward_sends_extracted_code_with_its_problem():
    class FakePool:
        def judge_many(self, jobs):
            assert jobs == [("a", "int main(){}\n"), ("b", None)]
            return [{"verdict": "AC", "passed": 2, "total": 2}, None]

    reward = judge_reward_fn(FakePool())
    assert reward(completions=[chat(GOOD), chat("no code")], problem_id=["a", "b"]) == [1.0, 0.0]


def test_pool_keeps_the_band_and_separates_dev():
    results = [{"id": f"p{i}", "difficulty": None, "n": 16, "correct": i % 17}
               for i in range(400)]
    train, dev = split_pool(results)
    assert train and dev
    assert all(0.10 <= e["solve_rate"] <= 0.60 for e in train + dev)
    assert not {e["id"] for e in train} & {e["id"] for e in dev}
    assert all(is_dev(e["id"]) for e in dev)
