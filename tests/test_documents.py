import numpy as np
import pytest
from engram.fast_doc import ReplayDocument
from engram.frozen_doc import Frozen
from engram.records import Records
from engram.semantic import Evidence
from engram.replay import TokenBank


@pytest.mark.parametrize(
    "vocab,n", [(248320, 65536), (248320, 65537), (4096, 2048), (248320, 32768)]
)
def test_storage(vocab, n):
    doc = np.random.default_rng(123).permutation(vocab)[:n]
    x = ReplayDocument(vocab)
    x.extend(doc[:15])
    x.extend(doc[15:])
    f = Frozen(doc, vocab)
    assert f.thaw().since(0) == doc.tolist()
    q = [int(doc[-4]), int(doc[37]), int(doc[103]), vocab - 1, 7]
    suffix = q + [7, 7, 7]
    h = x.freq.copy()
    for width in (256, 513, 2048):
        a = TokenBank(np.r_[doc, suffix], vocab).route(q, width)
        for b in (x, f):
            v = b.route(suffix, q, width)
            assert v[0] == a[0] and v[2:] == a[2:] and np.array_equal(v[1], a[1])
    with pytest.raises(ValueError):
        x.route(suffix, q, 1)
    assert np.array_equal(h, x.freq)


@pytest.mark.parametrize("frozen", [False, True])
def test_recent_evidence(frozen):
    d = [3] * 4096 + [900, 901, 903] + [3] * 35
    b = ReplayDocument(1000)
    b.extend(d)
    if frozen:
        b = Frozen(d, 1000)
    for q, expected in [([900, 901, 903], 1), ([911, 912], 0)]:
        assert b.route(q, q, 512, include_tail=True)[3] == expected


def test_exact_records():
    b = Records("kv")
    b.append("KEY x.a = 0003\nKEY y.a = foo")
    assert b.ask("GET x.a") == ("found", "0003")
    assert b.ask("GET x.b") == ("no_matching_record", None)
    b.append("KEY x.a = 0004")
    assert b.ask("GET x.a") == ("conflict", None)
    assert b.ask("summarize") == ("fallback", None)
    with pytest.raises(ValueError):
        Records("lantern")


def test_cross_and_fallback():
    class Mock:
        logit = -5

        def embed(self, lines):
            return np.tile(np.array([1, 0], dtype="f"), (len(lines), 1))

        def rank(self, q, lines):
            return np.array([self.logit if "door" in x else -6 for x in lines])

    m = Mock()
    assert Evidence(m).search("Who opened it?", k=1)[1] == "empty"
    plain = Evidence(m)
    plain.append("A man waited. Then Alice opened the door.")
    assert plain.search("Who opened it?", k=1)[1] == "dense"       # the name heuristic is opt-in
    e = Evidence(m, person_names=True)
    e.append("A man waited. Then Alice opened the door.")
    assert e.search("Who opened it?", k=1)[:2] == (
        ["Then Alice opened the door."],
        "person",
    )
    assert e.search("Where?", k=1)[1] == "dense"
    m.logit = 2
    assert e.search("Where?", k=1)[:2] == (["Then Alice opened the door."], "cross")


def test_sentence_index_is_built_on_the_first_search():
    class Counting:
        embedded = 0

        def embed(self, lines):
            Counting.embedded += len(lines)
            return np.tile(np.array([1, 0], dtype="f"), (len(lines), 1))

        def rank(self, q, lines):
            return np.array([2.0 if "door" in x else -6 for x in lines])

    e = Evidence(Counting())
    e.append("A man waited. Then Alice opened the door.")
    e.append("Rain fell.")
    assert Counting.embedded == 0 and e.nbytes() > 0
    assert e.search("Where?", k=1)[:2] == (["Then Alice opened the door."], "cross")
    assert Counting.embedded == 4                          # 3 sentences + the question
    e.search("Where?", k=1)
    assert Counting.embedded == 5                          # only the question again
