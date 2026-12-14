"""Reproduce the ten paired comparisons on verified public crop arrays."""
import argparse
from dataclasses import astuple
import hashlib
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from example_bank import create, select
from select_ink import (Box, controls, cover, density, grid, isolate, plan, pooled_window,
                        read_batch, represent, weights)


class Counted:
    def __init__(self, source):
        self.src, self.shape, self.dtype = source, source.shape, source.dtype
        self.calls = self.elements = 0

    def __getitem__(self, roi):
        a = self.src[roi]
        self.calls += 1
        self.elements += a.size
        return a


def digest(a):
    return hashlib.sha256(memoryview(a)).hexdigest()


def visit(boxes, shape):
    n = np.zeros(shape, np.int32)
    for b in boxes:
        n[b.roi] += 1
    return n


def cover_count(boxes, target):
    return int(np.count_nonzero((visit(boxes, target.shape) > 0) & target))


def match_cost(volume, anchors, others):
    def trace(boxes):
        return np.stack([volume[(slice(None), *b.roi)].mean((1, 2)) for b in boxes])
    return float(np.linalg.norm(trace(anchors)-trace(others), axis=1).mean())


def check_bank(bank, ct, ink, valid):
    visits = visit(bank.boxes, valid.shape)
    checked = 0
    for b, item in zip(bank.boxes, bank):
        assert np.array_equal(item["image"], ct[(slice(None), *b.roi)])
        assert np.array_equal(item["ink"], (ink & valid)[b.roi])
        assert np.array_equal(item["weight"], valid[b.roi]/visits[b.roi])
        checked += 1
    assert checked == len(bank)


def replay(src, spec, work, villa_coverage):
    def load(name, key):
        data = np.load(src/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        assert digest(data) == spec["checksums"][key]
        return data

    volume = load("pooled", "stack.npy")
    native = load("native", "native")
    ink, sup, val = [load(n, f"labels/{n}.png") > 0 for n in ("inklabels", "supervision", "validation")]
    target = ink & sup
    boxes = grid(sup.shape)
    out = {}
    support = [b for b in boxes if sup[b.roi].mean() >= 0.8]
    rect = [b for b in support if villa_coverage(ink[b.roi]) >= 0.1]
    pool = density(boxes, ink, sup)
    exact = [b for b in support if target[b.roi].mean() >= 0.1]
    assert exact == pool and set(pool) <= set(rect)
    out["D01"] = dict(eligible=len(support), rectangle_selected=len(rect), exact_selected=len(pool),
                      below_density_before=len(set(rect)-set(exact)), below_density_after=len(set(pool)-set(exact)))

    train_mask = sup & ~val
    trainable = [b for b in boxes if train_mask[b.roi].any()]
    def touches(b, border):
        return val[max(b.y-border, 0):b.y+b.h+border, max(b.x-border, 0):b.x+b.w+border].any()

    strict = isolate(trainable, val, 16)
    assert strict == [b for b in trainable if not touches(b, 16)]
    out["D02"] = dict(trainable=len(trainable), direct=int(sum(touches(b, 0) for b in trainable)),
                      within_16_before=int(sum(touches(b, 16) for b in trainable)),
                      within_16_after=int(sum(touches(b, 16) for b in strict)), kept=len(strict))

    ranked = sorted(pool, key=lambda b: -int(target[b.roi].sum()))
    ordered = cover(pool, target, 32)
    selected = ordered[:12]
    assert len(selected) == 12
    sensitivity = []
    for budget in (1, 4, 8, 12, 16, 24, 32):
        chosen = ordered[:budget]
        sensitivity.append(dict(budget=budget, used=len(chosen),
                                unique_before=cover_count(ranked[:budget], target),
                                unique_after=cover_count(chosen, target)))
    out["D03"] = dict(budget=12, unique_before=cover_count(ranked[:12], target),
                      unique_after=cover_count(selected, target), selected_yxhw=list(map(astuple, selected)),
                      sensitivity=sensitivity)

    labels, n = ndimage.label(target, np.ones((3, 3)))
    chosen = represent(boxes, target, n)
    def hits(windows):
        return int(len(np.unique(labels[(visit(windows, sup.shape) > 0) & target])))

    before = sorted(boxes, key=lambda b: -int(target[b.roi].sum()))[:n]
    assert hits(chosen) == n
    out["D04"] = dict(regions=n, budget=n, windows_used=len(chosen), regions_before=hits(before),
                      regions_after=hits(chosen))

    neg = [b for b in boxes if sup[b.roi].all() and not ink[b.roi].any()]
    xy = lambda rows: [(b.y, b.x) for b in rows]
    _, assignment = linear_sum_assignment(cdist(xy(selected), xy(neg)))
    nearby = [neg[j] for j in assignment]
    matched = controls(volume, boxes, selected, ink, sup)
    assert len(set(matched)) == 12 and set(matched) <= set(neg)
    out["D05"] = dict(controls=len(neg), pairs=len(selected),
                      mean_distance_before=match_cost(volume, selected, nearby),
                      mean_distance_after=match_cost(volume, selected, matched))

    rows = ranked[:64]
    assert len(rows) == 64
    count = visit(rows, sup.shape)
    w = weights(rows, sup)
    valid = (count > 0) & sup
    assert np.allclose(count*w, valid, rtol=0, atol=1e-14)
    ordinary = (count*target).sum()/(count*sup).sum()
    weighted = sum(w[b.roi][target[b.roi]].sum() for b in rows) / sum(w[b.roi].sum() for b in rows)
    out["D06"] = dict(max_visits=int(count.max()), unique_supervised=int(valid.sum()),
                      unique_ink=int(ink[valid].sum()), supervised_visits=int((count*sup).sum()),
                      ink_visits=int((count*target).sum()),
                      fraction_reference=float(ink[valid].mean()), fraction_before=float(ordinary),
                      fraction_after=float(weighted))

    z0, z1 = spec["source_z_half_open"]
    whole = Counted(native)
    for k in range(z0, z1, 4):
        pooled = np.rint(whole[k:k+4].mean(0)).astype(np.uint8)
        assert np.array_equal(pooled, volume[(k-z0)//4])
    reader = Counted(native)
    mismatches = 0
    for b in selected:
        got = pooled_window(reader, b, z0, 24)
        mismatches += int(np.count_nonzero(got != volume[(slice(None), *b.roi)]))
    assert mismatches == 0
    out["D07"] = dict(elements_before=whole.elements, elements_after=reader.elements,
                      output_values=reader.elements//4, disagreements=mismatches)

    def evaluate(order):
        source = Counted(volume)
        seen = []
        for batch in order:
            assert 0 < len(batch) <= 8
            seen.extend(batch)
            current = [rows[i] for i in batch]
            for image, box in zip(read_batch(source, current), current, strict=True):
                assert np.array_equal(image, volume[(slice(None), *box.roi)])
        assert sorted(seen) == list(range(len(rows)))
        return source.calls
    out["D08"] = dict(blocks_before=evaluate([range(j, j+8) for j in range(0, len(rows), 8)]),
                      blocks_after=evaluate(plan(rows)), examples=len(rows), block_side=128, capacity=8)

    path = work/(src.name+".sqlite")
    flat = work/(src.name+".raw")
    state = np.where(sup, 1+ink, 0).astype("u1")
    with flat.open("wb") as stream:
        for b in rows:
            stream.write(volume[(slice(None), *b.roi)].tobytes())
            stream.write(state[b.roi].tobytes())
    bank = create(path, volume, rows, ink, sup)
    check_bank(bank, volume, ink, sup)
    out["D09"] = dict(bytes_before=flat.stat().st_size,
                      bytes_after=path.stat().st_size, checked=len(rows),
                      sampled_pixels=int((count > 0).sum()))

    # Controlled edit: ignore a small high-overlap region in an independent review bank.
    peak = np.where(target, count, 0)
    y, x = map(int, np.unravel_index(peak.argmax(), peak.shape))
    edit = Box(y, x, 1, 1)
    original_state = np.array([[2]], np.uint8)
    copies = np.memmap(flat, mode="r+", dtype="u1", shape=(len(rows), volume.shape[0]+1, 128, 128))
    addresses = [(j, -1, y-b.y, x-b.x) for j, b in enumerate(rows)
                 if b.y <= y < b.y+b.h and b.x <= x < b.x+b.w]
    assert len(addresses) == count[y, x] and all(copies[k] == 2 for k in addresses)
    copies[addresses[0]] = 0
    stale_before = sum(int(copies[k] != 0) for k in addresses)
    del copies
    bank.revise(edit, original_state, np.zeros_like(original_state))
    revised = sup.copy()
    revised[y, x] = False
    check_bank(bank, volume, ink, revised)
    rejected = False
    try:
        bank.revise(edit, original_state, np.ones_like(original_state))
    except ValueError as exc:
        rejected = str(exc) == "annotation conflict"
    assert rejected
    stale_after = sum(int(bank[j]["weight"][a, c] != 0) for j, _, a, c in addresses)
    out["D10"] = dict(views=len(addresses), stale_before=stale_before, stale_after=stale_after,
                      rejected_stale_edit=rejected, edit_yx=[y, x])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    from vesuvius.ink_detection.data.patch_finding_default import labeled_patch_coverage
    code = Path(inspect.getsourcefile(labeled_patch_coverage))
    if digest(code.read_bytes()) != "439b6b0c25c1d496475399651ac3f3cbb03e96d6a76fdb4f2556f5acc4d03896":
        raise ValueError("use the pinned Villa code with LF line endings")
    meta = json.loads(args.manifest.read_bytes())
    sections = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, spec in sorted(meta.items()):
            sections[name] = replay(args.inputs/name, spec, Path(folder), labeled_patch_coverage)
        training = select(args.inputs/"PHerc0009B", Path(folder)/"train.sqlite", role="train", pair=True)
        assert len(training) == 24
    result = {"villa_file_sha256": digest(code.read_bytes()), "crops": sections}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
