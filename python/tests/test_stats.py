import pytest

from rocketcar.stats import wilson


@pytest.mark.parametrize("successes, n, low, high", [(8, 10, 0.490, 0.943), (0, 10, 0.0, 0.278), (500, 500, 0.992, 1.0), (450, 500, 0.871, 0.923)])
def test_wilson_matches_published_values(successes, n, low, high):
    assert wilson(successes, n) == pytest.approx((low, high), abs=6e-4)


def test_no_episodes_means_no_knowledge():
    assert wilson(0, 0) == (0.0, 1.0)
