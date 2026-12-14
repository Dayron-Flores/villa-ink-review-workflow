"""Synthetic edge cases for example extraction and storage. No network or GPU."""
import sqlite3

import numpy as np
import pytest

from example_bank import Bank, create, select
from select_ink import (Box, controls, cover, density, grid, isolate, plan, pooled_window,
                        read_batch, represent, weights)


def test_density_ignores_outside_supervision():
    a = np.eye(4, dtype=np.uint8)*255
    s = np.ones_like(a)
    s[0, 0] = 0
    boxes = grid(a.shape, 4, 2)
    assert density(boxes, a, s, min_ink=0.25) == []
    assert density(boxes, a, s, min_ink=3/16) == boxes
    assert density(boxes, a, 0*s, min_ink=0, min_support=0) == []


def test_isolation_border_and_diagonal():
    forbidden = np.eye(6)
    b = Box(0, 3, 2, 3)
    assert isolate([b], forbidden) == [b]
    assert isolate([b], forbidden, 1) == []
    with pytest.raises(ValueError):
        isolate([b], forbidden, -1)


def test_coverage_unique_and_ties():
    target = np.ones((3, 6), bool)
    a, b, c = [Box(0, x, 3, 3) for x in (0, 1, 3)]
    assert cover([a, b, c, a], target, 4) == [a, c]
    assert target.all()
    assert cover([a], ~target, 1) == []


def test_region_priority_and_connectivity():
    target = np.zeros((6, 6), bool)
    target[0, 0] = target[1, 1] = target[-1, -1] = True
    b = grid(target.shape, 3, 3)
    assert represent(b, target, 3) == [b[-1], b[0]]


def test_controls_global_assignment():
    # Costs [[2,3],[1,6]] if negative profiles are 4 and 9.
    ct = np.array([[[6, 3, 4, 9]]], dtype=np.uint8)
    ink = np.array([[1, 1, 0, 0]])
    boxes = grid(ink.shape, 1, 1)
    assert controls(ct, boxes, boxes[:2], ink, np.ones_like(ink)) == boxes[3:1:-1]
    with pytest.raises(ValueError):
        controls(ct, boxes, boxes[:2], ink, np.array([[1, 1, 0, 1]]))


def test_repeated_boxes_and_voids():
    a = Box(0, 0, 1, 2)
    w = weights([a, a], np.array([[1, 0, 1]]))
    assert np.array_equal(w, [[0.5, 0, 0]])


def test_depth_round_and_reject():
    ct = np.arange(8, dtype=np.uint8).reshape(4, 1, 2)
    ct[1] = [1, 2]
    box = Box(0, 0, 1, 2)
    assert np.array_equal(pooled_window(ct, box, 0, 1, 2), [[[0, 2]]])
    with pytest.raises(ValueError):
        pooled_window(ct, box, 1, 1)


def test_block_reads_rectangles_edge_and_duplicate():
    ct = np.arange(4*6*9).reshape(4, 6, 9)
    boxes = [Box(1, 1, 4, 6), Box(0, 1, 3, 3), Box(4, 6, 2, 3)]*2
    batches = list(plan(boxes, 4, 3))
    assert sorted(sum(batches, [])) == list(range(len(boxes)))
    for i, got in enumerate(read_batch(ct, boxes, 4)):
        assert np.array_equal(got, ct[(slice(None), *boxes[i].roi)])


@pytest.fixture()
def sample(tmp_path):
    ct = np.arange(3*7*9, dtype="u1").reshape(3, 7, 9)
    b = [Box(1, 1, 5, 7), Box(3, 5, 4, 4)]
    labels = np.zeros((7, 9), dtype="u1")
    path = tmp_path/"my sample #1.sqlite"
    bank = create(path, ct, b, labels, labels+1, side=4)
    return path, bank, ct


def test_bank_roundtrip_no_clobber(sample):
    path, bank, ct = sample
    assert np.array_equal(Bank(path)[-1]["image"], ct[:, 3:, 5:])
    assert np.allclose(bank[0]["weight"][2:, 4:], 0.5)
    with pytest.raises(FileExistsError):
        create(path, ct, bank.boxes, ct[0], ct[0])
    with sqlite3.connect(path) as db:
        raw = db.execute("SELECT pixels FROM ct WHERE y=0 AND x=0").fetchone()[0]
        tile = np.frombuffer(raw, "u1").reshape(3, 4, 4)
        assert not tile[:, 0].any() and not tile[:, :, 0].any()


def test_revise_propagates_and_rolls_back_first_tile_on_late_conflict(sample):
    path, bank, ct = sample
    region = Box(3, 5, 2, 2)
    base = np.ones((2, 2))
    stale = base.copy()
    stale[-1, -1] = 0
    with pytest.raises(ValueError, match="conflict"):
        bank.revise(region, stale, base+1)
    assert not bank[0]["ink"].any()
    bank.revise(region, base, base+1)
    assert bank[0]["ink"].sum() == Bank(path)[1]["ink"].sum() == 4
    bank.revise(region, base+1, base*0)
    assert not bank[1]["weight"][:2, :2].any()
    assert np.array_equal(bank[0]["image"], ct[:, 1:6, 1:8])
    with pytest.raises(ValueError):
        bank.revise(Box(0, 0, 2, 2), base*0, base+1)


def test_reserved_only_source(tmp_path):
    for name in ("inklabels", "supervision", "validation", "pooled"):
        np.save(tmp_path/(name+".npy"), np.ones((2, 4, 4) if name == "pooled" else (4, 4), dtype="u1"))
    file = tmp_path/"examples.sqlite"
    with pytest.raises(ValueError, match="no eligible"):
        select(tmp_path, file, role="train", size=2, stride=1)
    assert not file.exists()
    assert select(tmp_path, file, role="review", size=2, stride=1).role == "review"
