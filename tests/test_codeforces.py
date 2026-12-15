from data.codeforces import MIN_HIDDEN, convert, reject_reason, statement

NEW = 1_735_000_000  # December 2024


def row(**changes):
    base = {
        "id": "2063/A", "contest_id": "2063", "index": "A", "title": "T",
        "contest_start": NEW, "time_limit": 1.0, "rating": 800, "tags": ["math"],
        "description": "Add one.", "input_format": "n", "output_format": "n+1", "note": None,
        "interaction_format": None, "input_mode": "stdio", "generated_checker": None,
        "executable": True, "generated_tests": 10, "official_tests_complete": False,
        "examples": [{"input": "1\n", "output": "2\n"}],
        "official_tests": [{"input": "1\n", "output": "2\n"}, {"input": "2\n", "output": "3\n"}],
    }
    return {**base, **changes}


GENERATED = [{"input": f"{i}\n", "output": f"{i + 1}\n"} for i in range(10, 20)]


def test_usable_problem():
    assert reject_reason(row()) is None


def test_rejections():
    assert reject_reason(row(contest_start=1_700_000_000)) == "released before the split date"
    assert reject_reason(row(interaction_format="ask")) == "interactive"
    assert reject_reason(row(generated_checker="print(1)")) == "needs a checker"
    assert reject_reason(row(executable=False)) == "dataset could not run solutions on it"
    assert reject_reason(row(generated_tests=0)) == "tests are incomplete"


def test_statement_includes_formats_and_examples():
    text = statement(row())
    for part in ("Add one.", "Input\n\nn", "Output\n\nn+1", "Sample Input 1\n\n1"):
        assert part in text


def test_examples_are_not_reused_as_hidden_tests():
    problem = convert(row(), GENERATED)
    inputs = [t["input"] for t in problem["tests"]["hidden"]]
    assert "1\n" not in inputs
    assert inputs[0] == "2\n"  # official before generated
    assert len(inputs) == 11
    assert problem["id"] == "cf_2063_A"
    assert problem["time_limit"] == 4.0


def test_too_few_tests_is_dropped_unless_official_set_is_complete():
    assert convert(row(), GENERATED[: MIN_HIDDEN - 2]) is None
    complete = convert(row(official_tests_complete=True, generated_tests=0), [])
    assert len(complete["tests"]["hidden"]) == 2
