"""Held-out set: the frozen manifest and the loader. Needs no downloaded data."""

import base64
import json
import os
import pickle
import zlib

import pytest

from data.livecodebench import MANIFEST, SPLIT_DATE, checker_reason, decode_private

ENTRIES = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]


def test_every_heldout_problem_is_after_the_split_date():
    assert SPLIT_DATE == "2024-10-01"
    assert all(e["release_date"] >= SPLIT_DATE for e in ENTRIES if e["split"] == "heldout")


def test_manifest_is_well_formed():
    ids = [e["id"] for e in ENTRIES]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 150
    assert all(e["n_public"] > 0 and e["n_hidden"] > 0 and len(e["sha256"]) == 64
               for e in ENTRIES)


def _pack(obj) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()


def test_decode_hidden_tests():
    tests = [{"input": "1\n", "output": "2\n", "testtype": "stdin"}]
    assert decode_private(_pack(json.dumps(tests))) == tests


def test_decode_refuses_a_pickle_that_would_run_code():
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    with pytest.raises(pickle.UnpicklingError):
        decode_private(_pack(Evil()))


@pytest.mark.parametrize("statement, flagged", [
    ("The absolute or relative error must be at most 10^{-6}.", True),
    ("If there are multiple solutions, you may print any of them.", True),
    ("Print the sum of the integers.", False),
])
def test_checker_detection(statement, flagged):
    assert (checker_reason(statement) is not None) == flagged
