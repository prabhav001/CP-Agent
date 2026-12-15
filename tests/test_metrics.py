import pytest

from eval.metrics import bootstrap_ci, pass_at_k


@pytest.mark.parametrize("n, c, k, want", [
    (16, 4, 1, 0.25),
    (16, 0, 8, 0.0),
    (16, 16, 1, 1.0),
    (16, 9, 8, 1.0),   # only 7 wrong, so any 8 include a correct one
    (4, 1, 2, 0.5),
])
def test_pass_at_k(n, c, k, want):
    assert pass_at_k(n, c, k) == pytest.approx(want)


def test_pass_at_k_rejects_bad_input():
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)


def test_bootstrap_contains_mean_and_is_reproducible():
    values = [0.0] * 70 + [1.0] * 30
    low, high = bootstrap_ci(values)
    assert low < 0.3 < high
    assert (low, high) == bootstrap_ci(values)
