from eval.ollama import NUM_CTX, request_body, result_row
from eval.prompting import messages


def test_request_uses_the_shared_prompt_and_settings():
    body = request_body("m", "Add two numbers.", temperature=0.8, max_tokens=1024, seed=3)
    assert body["messages"] == messages("Add two numbers.")
    assert body["options"] == {"temperature": 0.8, "num_predict": 1024, "num_ctx": NUM_CTX,
                               "seed": 3}
    assert body["stream"] is False


def test_result_row_counts_verdicts():
    generation = {"id": "p", "difficulty": "easy", "replies": ["a", "b", "c"]}
    row = result_row(generation, [{"verdict": "AC"}, None, {"verdict": "WA"}])
    assert row["verdicts"] == ["AC", "NOCODE", "WA"]
    assert (row["n"], row["correct"]) == (3, 1)
    assert row["replies"] == generation["replies"]
