"""Regression controls independent of the public measurements."""
import numpy as np
import pytest

from adaptive import FrozenBank, batches, improve_cover, local_controls, pack, pooled_tiles
from example_bank import create
from select_ink import Box, grid, cover, plan


def test_exchange_escapes_greedy_trap():
    # Middle four pixels win a tie, leaving the budget unable to cover both ends.
    rows = [Box(0,2,1,4),Box(0,0,1,4),Box(0,4,1,4)]
    target = np.ones((1,8),bool)
    assert cover(rows,target,2)[0] == rows[0]
    assert set(improve_cover(rows,target,2)) == set(rows[1:])
    assert not improve_cover(rows,~target,2)


def test_refinement_uses_real_pixels_at_irregular_edges():
    y = np.random.default_rng(42).integers(0,2,(19,23),dtype=np.uint8)
    rows = grid(y.shape,7,3)
    def hits(boxes):
        mask = np.zeros_like(y)
        for b in boxes:
            mask[b.roi] = 1
        return (y*mask).sum()
    assert hits(improve_cover(rows,y,5)) >= hits(cover(rows,y,5))
    with pytest.raises(ValueError):
        improve_cover(rows+rows[:1],y,5)


def test_matching_respects_the_spatial_limit():
    ct = np.array([[[9,0,9,9,9]]],dtype="u1")
    ink = np.array([[1,0,0,0,0]])
    valid = np.ones_like(ink)
    b = grid(ink.shape,1,1)
    assert local_controls(ct,b,[b[0]],ink,valid,1.5) == [b[1]]
    assert local_controls(ct,b,[b[0]],ink,valid,2.1) == [b[2]]
    with pytest.raises(ValueError):
        local_controls(ct,b,[b[0]],ink,ink,1.5)


def test_block_plan_permutation_with_repeated_and_uneven_batches():
    boxes = grid((17,21),5,4)
    boxes += boxes[:2]
    selected = batches(boxes,6,5)
    assert sorted(j for batch in selected for j in batch) == list(range(len(boxes)))
    assert max(map(len,selected)) == 5
    def cost(order):
        return sum(len({k for j in batch for k in boxes[j].blocks(6)}) for batch in order)
    assert cost(selected) <= cost(plan(boxes,6,5))


def test_tile_pool_exact_even_rounding_and_partial_edges():
    image = np.arange(8*8*12,dtype="u1").reshape(8,8,12)
    expected = np.rint(image.reshape(2,4,8,12).mean(1)).astype("u1")
    seen = []
    def block(y,x):
        seen.append((y,x))
        return image[:,y:y+4,x:x+4]
    b = [Box(1,2,4,6),Box(3,5,5,7)]
    got = pooled_tiles(block,b,0,groups=2,side=4)
    assert len(set(seen)) == len(seen)
    for result,box in zip(got,b):
        assert np.array_equal(result,expected[(slice(None),*box.roi)])
    with pytest.raises(ValueError):
        pooled_tiles(block,b,1,groups=2,side=4)


@pytest.mark.parametrize("layout",["dense","sparse","off-grid"])
def test_freeze_is_exact_preserves_roles_and_does_not_clobber(tmp_path,layout):
    rng = np.random.default_rng(901)
    vol = rng.integers(0,256,(8,128,128),dtype="u1")
    ink, sup = rng.integers(0,2,(2,128,128),dtype="u1")
    boxes = grid(ink.shape,64,16 if layout=="dense" else 64)
    if layout == "off-grid":
        boxes.append(Box(1,2,17,19))
    bank = create(tmp_path/"bank.sqlite",vol,boxes,ink,sup,role="review")
    path = tmp_path/"frozen.zip"
    meta = pack(bank,path,16)
    frozen = FrozenBank(path)
    assert frozen.boxes == boxes and frozen.role == bank.role
    assert path.stat().st_size <= meta["independent"]
    if layout == "dense":
        assert meta["layout"] == "tiles"
    if layout == "off-grid":
        assert meta["layout"] == "independent" and "tiles" not in meta
    for j in [*range(len(boxes)),-1]:
        a,b = frozen[j],bank[j]
        assert all(np.array_equal(a[k],b[k]) for k in ("image","ink","weight"))
    with pytest.raises(FileExistsError):
        pack(bank,path)
