from concurrent.futures import ProcessPoolExecutor

import pytest

from rocketcar import paths
from rocketcar.luck import measure

pytestmark = pytest.mark.skipif(not paths.APP.exists(), reason="no build: run `make build`")


def test_luck_counts_the_same_number_of_episodes_for_every_car():
    """Coasting parks about half of the time from the practice starts. Counting whatever ends first would give far more, because parking is quick."""
    with ProcessPoolExecutor(1) as pool:
        assert 60 <= pool.submit(measure, "hands off", cars=100, per_car=2).result(timeout=60) <= 140
