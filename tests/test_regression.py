import copy
import json

from eval import regression
from eval.regression import BASE_DEV, BASE_HELDOUT, TRAINED_DEV, TRAINED_HELDOUT, check, compare


def score(mean, low):
    return {"pass@1": {"mean": mean, "ci95": [low, mean + 0.05]}}


GOOD = {"scores": {BASE_DEV: score(0.25, 0.2), TRAINED_DEV[0]: score(0.5, 0.4),
                   BASE_HELDOUT: score(0.09, 0.06), TRAINED_HELDOUT: score(0.14, 0.1)}}


def test_committed_results_pass():
    assert check(json.loads(regression.RESULTS.read_text(encoding="utf-8"))) == []


def test_a_gain_inside_the_noise_fails():
    bad = copy.deepcopy(GOOD)
    bad["scores"][TRAINED_DEV[0]] = score(0.3, 0.22)
    assert len(check(GOOD)) == 0 and len(check(bad)) == 1


def test_rebuilt_results_may_not_drift():
    moved = copy.deepcopy(GOOD)
    moved["scores"][BASE_DEV] = score(0.35, 0.3)
    assert compare(GOOD, GOOD) == [] and len(compare(GOOD, moved)) == 1
