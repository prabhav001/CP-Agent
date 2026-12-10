"""CodeContests filtering and the held-out overlap check. Needs no downloaded data."""

import json

from data.codecontests import (
    MAX_HIDDEN,
    MIN_HIDDEN,
    TRAIN_MANIFEST,
    convert,
    reference_solutions,
    reject_reason,
)
from data.dedup import HeldOutIndex, normal_title
from data.livecodebench import MANIFEST as HELDOUT_MANIFEST

STATEMENT = ("You are given an array of n integers. Find the largest sum of any two different "
             "elements of the array and print that sum on a single line.")


def _load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def row(**changes):
    tests = {"input": [f"{i}\n" for i in range(40)], "output": [f"{i}\n" for i in range(40)]}
    base = {
        "name": "76_B. Mice", "description": STATEMENT, "input_file": "", "output_file": "",
        "is_description_translated": False, "source": 2, "cf_rating": 1200,
        "public_tests": {"input": ["a\n"], "output": ["a\n"]},
        "private_tests": {"input": [], "output": []},
        "generated_tests": tests,
        "solutions": {"language": [1, 2], "solution": ["print()", "int main(){}"]},
    }
    return base | changes


def test_training_manifest_is_separate_from_heldout():
    train = _load(TRAIN_MANIFEST)
    heldout_ids = {e["id"] for e in _load(HELDOUT_MANIFEST)}
    ids = [e["id"] for e in train]
    assert len(ids) == len(set(ids))
    assert not heldout_ids & set(ids)
    assert all(e["split"] == "train_candidate" and e["n_hidden"] >= MIN_HIDDEN
               and len(e["sha256"]) == 64 for e in train)


def test_good_row_is_converted_with_capped_tests():
    r = row()
    assert reject_reason(r) is None
    problem = convert("cc_00000_0001", r)
    assert len(problem["tests"]["hidden"]) == MAX_HIDDEN
    assert convert("cc_00000_0001", r) == problem  # test sampling is reproducible
    assert reference_solutions(r) == ["int main(){}"]


def test_rejections():
    assert reject_reason(row(input_file="in.txt")) == "uses files"
    assert reject_reason(row(solutions={"language": [1], "solution": ["x"]})) == "no C++ solution"
    assert reject_reason(row(description="x" * 5000)) == "statement too long"


def test_too_few_tests():
    assert convert("p", row(generated_tests={"input": ["1"], "output": ["1"]})) is None


def test_normal_title():
    assert normal_title("76_B. Mice") == normal_title("Mice") == "mice"


def test_overlap_detection():
    index = HeldOutIndex([{"id": "h1", "title": "Pair Sum", "statement": STATEMENT}])
    assert index.overlap("pair sum", "something else entirely") == "same title"
    assert index.overlap("Other", STATEMENT + " Good luck.") == "similar statement"
    assert index.overlap("Other", "Count the vowels in the given string and print it.") is None
