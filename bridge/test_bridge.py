"""Synthetic negative controls for the prepared-crop export boundary."""
import numpy as np
import pytest

import roundtrip
from example_bank import Box, create


@pytest.fixture()
def fixture(tmp_path):
    ct = np.arange(24*10*12, dtype=np.uint8).reshape(24, 10, 12)
    ink = np.zeros((10,12), np.uint8)
    sup = np.full_like(ink, 255)
    val = np.zeros_like(ink)
    val[3,4] = ink[3,4] = 255
    # Carry an untouched, unsupervised original ink label through the export.
    sup[2,3], ink[2,3] = 0, 255
    for name, a in zip(("pooled", *roundtrip.NAMES), (ct, ink, sup, val), strict=True):
        np.save(tmp_path/(name+".npy"), a, allow_pickle=False)
    path, anchor = tmp_path/"bank.sqlite", tmp_path/"anchor.json"
    bank = create(path, ct, [Box(0,0,6,6),Box(1,1,7,8)], ink, sup, side=3)
    roundtrip.bind(tmp_path, path, anchor)
    return (tmp_path, path, anchor), bank, (ct, ink, sup, val)


def edit(bank, y, x, state):
    region = Box(y,x,1,1)
    old, rev = bank.snapshot(region)
    bank.revise(region, old, np.full_like(old,state), revision=rev)


def test_overlapping_edit_counted_once_and_untouched_ink_preserved(fixture):
    args, bank, (_, ink, sup, val) = fixture
    edit(bank, 2, 2, 2)
    _, (new_ink,new_sup,new_val), report = roundtrip.apply_edits(*args)
    assert report["changed_states"] == 1
    assert new_ink[2,3] == 255 and new_ink[2,2] == 255
    assert np.count_nonzero(new_ink != ink) == 1
    assert np.array_equal(new_sup,sup) and np.array_equal(new_val,val)


def test_reject_entire_export_if_even_one_edit_is_reserved(fixture):
    args, bank, _ = fixture
    edit(bank, 1, 1, 2)
    edit(bank, 3, 4, 0)
    out = args[0]/"refused"
    with pytest.raises(ValueError,match="reserved validation"):
        roundtrip.export(*args,out)
    assert not out.exists()


def test_refuse_different_ct_at_same_size(fixture):
    args, _, (ct,*_) = fixture
    np.save(args[0]/"pooled.npy", np.roll(ct,1,axis=1))
    with pytest.raises(ValueError,match="bank CT"):
        roundtrip.apply_edits(*args)


def test_refuse_unregistered_shape_or_wrong_depth(fixture):
    args, _, (ct, ink, *_) = fixture
    np.save(args[0]/"inklabels.npy", np.repeat(ink, 4, axis=1))
    with pytest.raises(ValueError,match="co-registered"):
        roundtrip.apply_edits(*args)
    np.save(args[0]/"pooled.npy", ct[:17])
    with pytest.raises(ValueError,match="24-plane"):
        roundtrip.apply_edits(*args)


def test_refuse_stale_validation_even_outside_bank(fixture):
    args, _, (_, _, _, val) = fixture
    val[-1,-1] = 255
    np.save(args[0]/"validation.npy",val)
    with pytest.raises(ValueError,match="changed since binding"):
        roundtrip.apply_edits(*args)


def test_refuse_edited_initial_bank_and_existing_destination(fixture):
    args, bank, _ = fixture
    edit(bank,2,2,2)
    with pytest.raises(ValueError,match="unedited"):
        roundtrip.bind(args[0],args[1],args[0]/"different.json")
    with pytest.raises(FileExistsError):
        roundtrip.export(*args,args[0])


def test_failure_does_not_publish_partial_labels(fixture, monkeypatch):
    args, _, _ = fixture
    def fail(stage,*_):
        stage.mkdir()
        (stage/"incomplete").write_bytes(b"partial")
        raise OSError("test interruption")
    monkeypatch.setattr(roundtrip,"write_segment",fail)
    out = args[0]/"incomplete"
    with pytest.raises(OSError):
        roundtrip.export(*args,out)
    assert not out.exists()
