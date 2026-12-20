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


def test_routes_by_coverage_of_the_question_words():
    rng = np.random.default_rng(1)
    x = rng.integers(10, 1000, 50_000)
    x[30_000:30_004] = [6001, 6002, 7, 6003]
    lexical = np.array([6001, 6002, 6003, 500])                # every rare word sits in one window
    latent = np.array([6001, 6100, 6101, 6102, 500])               # linked only by meaning: two words never occur
    bank = TokenBank(np.concatenate([x, lexical]), 8000)
    use, ids, ranges, c = bank.route(lexical, 512)
    assert use and c == 1.0 and ranges[0][0] <= 30_000 < ranges[0][1]
    bank = TokenBank(np.concatenate([x, latent]), 8000)
    use, _, _, c = bank.route(latent, 512)
    assert not use and c < 0.4
    short = TokenBank(np.concatenate([x[:300], latent]), 8000)
    assert short.route(latent, 512)[0]                       # everything fits: replay is exact


def test_mixed_reads_the_lexical_and_the_voted_windows():
    rng = np.random.default_rng(2)
    x = rng.integers(10, 1000, 50_000)
    x[10_000:10_003] = [7001, 7002, 7003]                     # lexical match
    question = np.array([7001, 7002, 7003, 500])
    bank = TokenBank(np.concatenate([x, question]), 8000)
    votes = np.zeros(50_100 // 32)
    votes[(40_000 + 100) // 32] = 3.0                          # attention points elsewhere (offset 100)
    votes[5] = 1.0
    ranges = bank.mixed(question, 2048, votes, chunk=32, offset=100)
    assert ranges[-1] == (len(bank.x) - 1024, len(bank.x))
    assert any(lo <= 10_000 < hi for lo, hi in ranges[:-1])
    assert any(lo <= 40_000 < hi for lo, hi in ranges[:-1])
    assert sum(b - a for a, b in ranges) <= 2048
    assert all(b <= c for (_, b), (c, _) in zip(ranges, ranges[1:]))


def test_prefer_replay_needs_coverage_and_an_answer():
    from engram.replay import prefer_replay
    assert prefer_replay(0.8, " 58052.")
    assert not prefer_replay(0.8, "None of the characters mentioned have been to Dresden.")
    assert not prefer_replay(0.2, "Yuki")
