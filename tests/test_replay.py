import numpy as np

from engram.replay import TokenBank


def test_selects_the_window_holding_the_rare_match():
    rng = np.random.default_rng(0)
    x = rng.integers(10, 1000, 50_000)
    fact = np.array([5001, 5002, 5003, 7, 5004])            # rare ids, placed once
    x[20_000:20_005] = fact
    question = np.array([5001, 5002, 5003, 9, 9])
    bank = TokenBank(np.concatenate([x, question]), 8000)
    (lo, hi), tail = bank.choose(question, 512)
    assert lo <= 20_000 and 20_005 <= hi and hi - lo == 256
    assert tail[1] == len(bank.x)
    ids, _ = bank.window(question, 512)
    assert len(ids) == 512


def test_falls_back_to_the_tail_without_rare_tokens():
    x = np.tile(np.arange(10, 20), 5000)
    bank = TokenBank(x, 100)
    assert bank.choose(np.array([11, 12]), 512) == [(len(x) - 512, len(x))]
    assert bank.x.dtype == np.uint16 and TokenBank(x, 100_000).x.dtype == np.uint32
