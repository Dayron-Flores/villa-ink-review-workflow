"""Try stronger controls and record both benefits and costs. No network."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Barrier
from time import perf_counter_ns
import zlib

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from example_bank import Bank, create
from replay import Counted, check_bank, match_cost, visit
from select_ink import (controls, cover, density, grid, interior_weights, isolate, plan, pooled_window,
                        read_batch, represent, weights)


def elapsed(call):
    start = perf_counter_ns()
    result = call()
    return result, round((perf_counter_ns()-start)/1e6, 3)


def paired(first, second, n=5):
    """Warm both, then alternate which arm is measured first."""
    assert first() == second()
    times = [[], []]
    for j in range(n):
        for k in (j % 2, 1-j % 2):
            _, ms = elapsed((first, second)[k])
            times[k].append(ms)
    return dict(control_ms=times[0], alternative_ms=times[1])


def coverage(target, rows):
    # Local set union over the small boxes, independent of the greedy score.
    hit = np.zeros_like(target)
    count = 0
    for b in rows:
        count += int(np.count_nonzero(target[b.roi] & ~hit[b.roi]))
        hit[b.roi] = True
    return count


def selection(ink, sup, val, vol, result):
    from vesuvius.ink_detection.data.patch_finding_default import labeled_patch_coverage
    boxes = grid(sup.shape)
    target = ink & sup
    supported = [b for b in boxes if sup[b.roi].mean() >= 0.8]
    rect = np.array([labeled_patch_coverage(ink[b.roi]) for b in supported])
    result["D01"] = []
    for threshold in (0.05, 0.10, 0.20):
        exact = density(boxes, ink, sup, min_ink=threshold)
        assert exact == [b for b in supported if target[b.roi].mean() >= threshold]
        result["D01"].append([threshold, int((rect >= threshold).sum()), len(exact)])
    train = sup & ~val
    trainable = [b for b in boxes if train[b.roi].any()]
    result["D02"] = []
    for margin in (0, 8, 16, 32):
        clean = isolate(trainable, val, margin)
        forbidden = ndimage.maximum_filter(val, size=1+2*margin, mode="constant")
        assert clean == [b for b in trainable if not forbidden[b.roi].any()]
        result["D02"].append([margin, len(clean), coverage(train & ink, clean)])
    pool = density(boxes, ink, sup)
    ranked = sorted(pool, key=lambda b: -int(target[b.roi].sum()))
    independent = []
    for b in ranked:
        if all(abs(b.y-a.y) >= 128 or abs(b.x-a.x) >= 128 for a in independent):
            independent.append(b)
        if len(independent) == 24:
            break
    assert len(independent) >= 12
    wider = cover(pool, target, 24)
    chosen = wider[:12]
    random = [coverage(target, [pool[j] for j in np.random.default_rng(s).choice(
        len(pool), 12, replace=False)]) for s in range(100)]
    result["D03"] = dict(random=random, top=coverage(target, ranked[:12]),
                         disjoint=coverage(target, independent[:12]), marginal=coverage(target, chosen),
                         sensitivity=[[k, len(independent[:k]), coverage(target, independent[:k]),
                                       len(wider[:k]), coverage(target, wider[:k])] for k in (4,8,12,16,24)])
    labels, n = ndimage.label(target, np.ones((3, 3)))
    def maxima(rows):
        return np.maximum.reduce([np.bincount(labels[b.roi].ravel(), minlength=n+1)[1:] for b in rows])
    best = maxima(boxes)
    reps = represent(boxes, target, n)
    result["D04"] = dict(best=best.tolist(), representatives=maxima(reps).tolist(),
                         coverage=maxima(cover(boxes, target, n)).tolist())
    # Withhold odd planes from matching to avoid scoring on its own objective.
    negatives = [b for b in boxes if sup[b.roi].all() and not ink[b.roi].any()]
    xy = lambda rows: np.array([(b.y, b.x) for b in rows])
    _, idx = linear_sum_assignment(cdist(xy(chosen), xy(negatives)))
    near = [negatives[i] for i in idx]
    matched = controls(vol[::2], boxes, chosen, ink, sup)
    result["D05"] = {}
    for key, rows in (("spatial", near), ("profile", matched)):
        distance = np.linalg.norm(xy(rows)-xy(chosen), axis=1).mean()
        result["D05"][key] = dict(held_out_distance=match_cost(vol[1::2], chosen, rows),
                                  xy_distance=float(distance), unique_negative_area=coverage(sup, rows))
    return ranked[:64], chosen


def storage(folder, vol, ink, sup, rows, key, report, timing):
    path = folder/(key+".sqlite")
    flat = folder/(key+".raw")
    state = np.where(sup, 1+ink, 0).astype(np.uint8)
    def write_flat():
        with flat.open("wb") as stream:
            for b in rows:
                stream.write(vol[(slice(None), *b.roi)].tobytes())
                stream.write(state[b.roi].tobytes())
    _, write_a = elapsed(write_flat)
    bank, write_b = elapsed(lambda: create(path, vol, rows, ink, sup))
    check_bank(bank, vol, ink, sup)
    order = np.random.default_rng(42).permutation(len(rows))
    records = np.memmap(flat, dtype="u1", mode="r", shape=(len(rows), 25, 128, 128))
    def flat_item(j):
        a = records[j].copy()
        return dict(image=a[:-1], ink=a[-1] == 2, weight=bank.reciprocal[rows[j].roi]*(a[-1] != 0))
    def scan(get):
        h = hashlib.sha256()
        for j in order:
            item = get(j)
            for name in ("image", "ink", "weight"):
                h.update(item[name])
        return h.hexdigest()
    timing[key] = paired(lambda: scan(flat_item), lambda: scan(bank.__getitem__))
    timing[key]["one_build_ms"] = [write_a, write_b]
    small_path = folder/(key+"-32.sqlite")
    small = create(small_path, vol, rows, ink, sup, side=32)
    check_bank(small, vol, ink, sup)
    assert scan(small.__getitem__) == scan(flat_item)
    report[key] = dict(samples=len(rows), flat_bytes=flat.stat().st_size,
                       smaller_tiles_bytes=small_path.stat().st_size,
                       independent_compressed_bytes=sum(len(zlib.compress(r, 1)) for r in records),
                       bank_bytes=path.stat().st_size, identical=scan(flat_item) == scan(bank.__getitem__))
    return bank


def revisions(bank, path, vol, ink, sup):
    # A full 128² crop crosses several tiles and overlaps other sampled windows.
    b = bank.boxes[0]
    second = Bank(path)
    old, rev = bank.snapshot(b)
    changed = np.where(old == 2, 1, 2).astype("u1")
    second.revise(b, old, changed)
    second.revise(b, changed, old)
    # Value-only callers cannot see the edit followed by the undo.
    bank.revise(b, old, changed)
    bank.revise(b, changed, old)
    try:
        bank.revise(b, old, changed, revision=rev)
    except ValueError as exc:
        assert str(exc) == "revision conflict"
    else:
        raise AssertionError("a stale snapshot overwrote a newer revision")
    current, rev = bank.snapshot(b)
    stale = current.copy()
    stale[-1,-1] = (int(stale[-1,-1])+1) % 3
    try:
        bank.revise(b, stale, changed, revision=rev)
    except ValueError as exc:
        assert str(exc) == "annotation conflict"
    else:
        raise AssertionError("a final tile mismatch failed to roll back")
    after, same_rev = second.snapshot(b)
    assert np.array_equal(after, old) and rev == same_rev
    barrier = Barrier(2)
    def write(handle):
        baseline, token = handle.snapshot(b)
        barrier.wait(timeout=10)
        try:
            handle.revise(b, baseline, changed, revision=token)
            return "commit"
        except ValueError as exc:
            return str(exc)
    with ThreadPoolExecutor(max_workers=2) as pool:
        status = sorted(pool.map(write, (bank, second)))
    assert status == ["commit", "revision conflict"]
    new_ink, new_sup = ink.copy(), sup.copy()
    new_ink[b.roi] = changed == 2
    new_sup[b.roi] = True
    check_bank(bank, vol, new_ink, new_sup)
    final, token = second.snapshot(b)
    assert np.array_equal(final, changed) and token == rev+1
    second.revise(b, final, old, revision=token)
    check_bank(bank, vol, ink, sup)
    return dict(tiles=len(list(b.blocks(bank.side))), concurrent=status, unchanged_after_rollback=True,
                stale_after_undo_accepted_without_token=True, stale_after_undo_with_token=False,
                verified_after_edit_and_undo=len(bank))


class CompressedBlocks:
    """Local independent deflate streams. Only full aligned reads are allowed."""
    def __init__(self, path, source):
        self.path, self.shape, self.dtype = path, source.shape, source.dtype
        for b in grid(source.shape[1:], 128, 128):
            tile = np.ascontiguousarray(source[(slice(None), *b.roi)])
            (path/f"{b.y}-{b.x}.deflate").write_bytes(zlib.compress(tile, 1))

    def __getitem__(self, region):
        z, y, x = region
        assert z == slice(None) and x.stop-x.start == y.stop-y.start == 128
        data = (self.path/f"{y.start}-{x.start}.deflate").read_bytes()
        return np.frombuffer(zlib.decompress(data), self.dtype).reshape(self.shape[0], 128, 128)


def io(folder, vol, native, z0, ink, sup, rows, chosen, result, timing):
    def eager():
        whole = np.empty_like(vol)
        for k in range(24):
            whole[k] = np.rint(native[z0+k*4:z0+(k+1)*4].mean(0))
        return [hashlib.sha256(whole[(slice(None), *b.roi)].tobytes()).hexdigest() for b in chosen]
    def lazy():
        return [hashlib.sha256(pooled_window(native, b, z0, 24)).hexdigest() for b in chosen]
    timing["D07"] = paired(eager, lazy, 3)
    result["D07"] = dict(windows=len(chosen), identical=eager() == lazy())
    result["D08"] = []
    for capacity in (4, 8, 16):
        costs = []
        for method in ("ranked", "row_major", "planned"):
            order = sorted(rows) if method == "row_major" else rows
            batches = (plan(order, capacity=capacity) if method == "planned"
                       else [range(j, j+capacity) for j in range(0, len(order), capacity)])
            source = Counted(vol)
            for batch in batches:
                boxes = [order[j] for j in batch]
                for img, b in zip(read_batch(source, boxes), boxes, strict=True):
                    assert np.array_equal(img, vol[(slice(None), *b.roi)])
            costs.append(source.calls)
        result["D08"].append([capacity, *costs])
    backend = CompressedBlocks(folder, vol)
    def stream(optimize):
        order = rows if optimize else sorted(rows)
        batches = plan(order) if optimize else [range(j, j+8) for j in range(0, len(rows), 8)]
        hashes = {}
        for batch in batches:
            current = [order[j] for j in batch]
            for b, a in zip(current, read_batch(backend, current), strict=True):
                hashes[b] = hashlib.sha256(a).digest()
        return hashes
    timing["D08"] = paired(lambda: stream(False), lambda: stream(True), 3)
    result["D09"], timing["D09"] = {}, {}
    for tag, sample in (("sparse", chosen), ("dense", rows)):
        bank = storage(folder, vol, ink, sup, sample, tag, result["D09"], timing["D09"])
    result["D10"] = revisions(bank, folder/"dense.sqlite", vol, ink, sup)


def contextual(bank, vol, sup, val, ink):
    """Compare gradients on exactly the same union of valid output pixels."""
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(1)
    assert bank.role == "train"
    rows = bank.boxes
    centers, interior = interior_weights(rows, sup, halo=1)
    valid = (visit(centers, sup.shape) > 0) & sup
    assert not (val & (visit(rows, sup.shape) > 0)).any()
    padded = weights(rows, valid)
    channels = [4, 12, 19]
    ct = torch.from_numpy(vol[channels]).double()/255
    target = torch.from_numpy(ink).double()
    results = []
    for seed, batch_size in ((7, 4), (19, 7), (43, 12)):
        torch.manual_seed(seed)
        layer = torch.nn.Conv2d(3, 1, 3, dtype=torch.float64)
        order = np.random.default_rng(seed).permutation(len(rows))
        def backward(x, y, w, pad):
            z = F.conv2d(x, layer.weight, layer.bias, padding=pad)[:, 0]
            element = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            loss = (element*w).sum()
            loss.backward()
            return float(loss.detach())
        def gradient():
            out = torch.cat([p.grad.flatten() for p in layer.parameters()])
            layer.zero_grad(set_to_none=True)
            return out
        reference_loss = backward(ct[None], target[None], torch.from_numpy(valid/valid.sum()), 1)
        reference = gradient()
        record = dict(seed=seed, batch_size=batch_size, reference_loss=reference_loss)
        for key in ("unweighted", "weighted_padded", "weighted_interior"):
            pad = int(key == "weighted_padded")
            sites = rows if pad else centers
            field = dict(weighted_padded=padded, weighted_interior=interior, unweighted=valid)[key]
            denominator = sum(float(field[b.roi].sum()) for b in sites)
            loss = 0.0
            for j in range(0, len(rows), batch_size):
                ids = order[j:j+batch_size]
                volume = np.stack([bank[k]["image"][channels] for k in ids])
                x = torch.from_numpy(volume).double()/255
                y = torch.stack([target[sites[k].roi] for k in ids])
                w = torch.from_numpy(np.stack([field[sites[k].roi] for k in ids])/denominator)
                loss += backward(x, y, w, pad)
            error = float(torch.max(torch.abs(gradient()-reference)))
            record[key] = dict(gradient_error=error, loss_error=abs(loss-reference_loss))
        assert record["weighted_interior"]["gradient_error"] < 1e-11
        results.append(record)
    return dict(unique=int(valid.sum()), visits=int(sum(valid[b.roi].sum() for b in centers)), trials=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    args.work.mkdir(exist_ok=True)
    spec = json.loads(args.manifest.read_bytes())
    all_rows, measurements = {}, {}
    for case, meta in sorted(spec.items()):
        def array(name):
            a = np.load(args.inputs/case/(name+".npy"), mmap_mode="r", allow_pickle=False)
            key = dict(native="native", pooled="stack.npy").get(name, f"labels/{name}.png")
            assert hashlib.sha256(a).hexdigest() == meta["checksums"][key]
            return a
        vol, native = array("pooled"), array("native")
        ink, sup, val = [array(name)>0 for name in ("inklabels", "supervision", "validation")]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result, timing = {}, {}
            dense, chosen = selection(ink, sup, val, vol, result)
            if case == "PHerc0009B":
                from example_bank import select
                train = select(args.inputs/case, folder/"train.sqlite", role="train", pair=True)
                result["D06"] = contextual(train, vol, sup, val, ink)
            io(folder, vol, native, meta["source_z_half_open"][0], ink, sup,
               dense, chosen, result, timing)
            all_rows[case], measurements[case] = result, timing
    for name, records in (("challenge", all_rows), ("timings", measurements)):
        (args.work/(name+".json")).write_text(json.dumps(records, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
