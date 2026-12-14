"""Exercise multi-tile edits via independent handles, including value reversals."""
import sqlite3

import numpy as np
import pytest

from example_bank import Bank, Box, create


@pytest.fixture()
def pair(tmp_path):
    p = tmp_path / "bank.sqlite"
    box = Box(1, 1, 5, 6)
    vol = np.arange(2*8*8, dtype=np.uint8).reshape(2, 8, 8)
    ink = np.eye(8, dtype=bool)
    return create(p, vol, [box], ink, np.ones_like(ink), side=3), Bank(p), box


def test_stale_after_reversal(pair):
    a, b, box = pair
    old, rev = a.snapshot(box)
    b.revise(box, old, old-1)
    b.revise(box, old-1, old)
    with pytest.raises(ValueError, match="revision conflict"):
        a.revise(box, old, old-1, revision=rev)
    unchanged, newer = a.snapshot(box)
    assert np.array_equal(old, unchanged) and newer == rev+2


def test_failed_tail_does_not_consume_counter(pair):
    a, b, box = pair
    old, rev = a.snapshot(box)
    wrong = old.copy()
    wrong[-1, -1] = 0
    with pytest.raises(ValueError, match="annotation conflict"):
        b.revise(box, wrong, old-1, revision=rev)
    assert a.snapshot(box)[1] == rev
    a.revise(box, old, old-1, revision=rev)
    assert b.snapshot(box)[1] == rev+1


def test_refuse_counter_wrap(pair):
    a, b, box = pair
    old, rev = a.snapshot(box)
    with sqlite3.connect(a.path, uri=True) as db:
        db.execute("PRAGMA user_version=2147483647")
    with pytest.raises(OverflowError):
        b.revise(box, old, old-1)
    assert np.array_equal(a.snapshot(box)[0], old)


def test_remove_context_before_counting_overlap(pair):
    from select_ink import interior_weights
    a, _, b = pair
    valid = np.ones(a.shape, bool)
    rows, w = interior_weights([b, Box(0, 0, 5, 6)], valid, halo=1)
    assert rows == [Box(2, 2, 3, 4), Box(1, 1, 3, 4)]
    assert w[1, 1] == 1 and w[2, 2] == 0.5 and w[5, 6] == 0
    with pytest.raises(ValueError):
        interior_weights([b], valid, halo=3)
