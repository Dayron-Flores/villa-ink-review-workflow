"""Bounded review selection, spatially constrained CT controls and batch scheduling."""
from dataclasses import astuple
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from select_ink import Box, _sums, isolate, plan, weights


def improve_cover(boxes, target, budget, passes=12):
    """Improve a greedy set by swaps. Return a fixed-size set, not nested prefixes."""
    if budget < 1 or passes < 0 or not boxes:
        raise ValueError("need a positive budget and candidate boxes")
    if len(set(boxes)) != len(boxes):
        raise ValueError("duplicate candidate")
    for b in boxes:
        b.check(target.shape)
    # Pixel counts are exact on the partition induced by all candidate edges.
    ys = sorted({0, target.shape[0]} | {p for b in boxes for p in (b.y, b.y+b.h)})
    xs = sorted({0, target.shape[1]} | {p for b in boxes for p in (b.x, b.x+b.w)})
    if len(boxes)*(len(ys)-1)*(len(xs)-1) > 16_000_000:
        raise ValueError("partition too large, use a coarser candidate grid")
    counts = np.add.reduceat(np.add.reduceat(target > 0, ys[:-1], axis=0), xs[:-1], axis=1)
    cells = np.zeros((len(boxes), *counts.shape), bool)
    for i, b in enumerate(boxes):
        cells[i, ys.index(b.y):ys.index(b.y+b.h), xs.index(b.x):xs.index(b.x+b.w)] = True
    positive = counts > 0
    a = cells[:, positive].astype(np.float64)
    mass = counts[positive].astype(np.float64)
    if not mass.size:
        return []
    chosen = []
    visited = np.zeros_like(mass)
    for _ in range(min(budget, len(a))):
        gain = a @ (mass*(visited == 0))
        i = int(gain.argmax())
        if gain[i] == 0:
            break
        chosen.append(i)
        visited += a[i]
    # A dense disjoint seed can win when adjacent high-value fields compete.
    apart = []
    for j in np.argsort(-(a @ mass),kind="stable"):
        b = boxes[j]
        if all(b.y+b.h <= t.y or t.y+t.h <= b.y or b.x+b.w <= t.x or t.x+t.w <= b.x
               for t in (boxes[k] for k in apart)):
            apart.append(int(j))
        if len(apart) == budget:
            break
    alternate = a[apart].sum(0)
    if mass[alternate > 0].sum() > mass[visited > 0].sum():
        visited, chosen = alternate, apart
        while len(chosen) < budget:
            gain = a @ (mass*(visited == 0))
            i = int(gain.argmax())
            if not gain[i]:
                break
            visited += a[i]
            chosen.append(i)
    for _ in range(passes):
        best = (0, None, None)
        for k, old in enumerate(chosen):
            scores = a @ (mass*(visited == a[old]))
            new = int(scores.argmax())
            if scores[new]-scores[old] > best[0]:
                best = (scores[new]-scores[old], k, new)
        _, k, new = best
        if new is None:
            break
        visited += a[new]-a[chosen[k]]
        chosen[k] = new
    return [boxes[i] for i in chosen]


def local_controls(volume, boxes, anchors, ink, valid, ratio=1.5):
    """Match mean CT profiles within a total XY distance cap relative to nearest assignment."""
    if not np.isfinite(ratio) or ratio < 1 or not anchors or not len(volume):
        raise ValueError("need anchors, CT and finite distance ratio >= 1")
    if volume.shape[1:] != ink.shape or valid.shape != ink.shape:
        raise ValueError("shape mismatch")
    candidates = list(dict.fromkeys(isolate(boxes, (valid == 0) | (ink > 0))))
    n = len(anchors)
    if len(candidates) < n:
        raise ValueError("insufficient fully supervised controls")
    for b in anchors:
        b.check(ink.shape)
        if not ((valid[b.roi] > 0) & (ink[b.roi] > 0)).any():
            raise ValueError("anchor has no supervised ink")
    combined = [*anchors, *candidates]
    if len({(b.h,b.w) for b in combined}) != 1:
        raise ValueError("match equal-sized windows")
    xy = [(b.y,b.x) for b in combined]
    spatial = cdist(xy[:n], xy[n:])
    profiles = np.stack([_sums(layer, combined) for layer in volume], axis=1)
    scores = cdist(profiles[:n], profiles[n:])/(combined[0].h*combined[0].w)
    ids = np.arange(n)
    def solve(cost):
        return linear_sum_assignment(cost)[1]
    near = solve(spatial)
    ceiling = spatial[ids,near].sum()*ratio
    best = near
    trial = solve(scores)
    if spatial[ids,trial].sum() <= ceiling:
        best = trial
    else:
        lo, hi = 0.0, max(1.0, float(scores.sum()))
        for _ in range(40):
            mid = (lo+hi)/2
            trial = solve(scores+mid*spatial)
            if spatial[ids,trial].sum() <= ceiling:
                hi = mid
                if scores[ids,trial].sum() < scores[ids,best].sum():
                    best = trial
            else:
                lo = mid
    return [candidates[i] for i in best]


def batches(boxes, side=128, capacity=8, passes=8):
    """Select a low-cost ordering, then swap pairs across batches to reduce distinct reads."""
    if min(side, capacity) <= 0 or passes < 0:
        raise ValueError("invalid batch settings")
    ids = list(range(len(boxes)))
    if not ids:
        return []
    def split(order):
        return [order[k:k+capacity] for k in range(0,len(order),capacity)]
    candidates = [split(ids), list(plan(boxes, side, capacity))]
    coords = [(b.y,b.x) for b in boxes]
    for axis in (0,1):
        for width in (1,side,2*side):
            candidates.append(split(sorted(ids, key=lambda i: (
                coords[i][axis]//width, coords[i][1-axis], coords[i][axis]))))
    # One bit per touched block. Swapping two reads then takes two ORs and bit counts.
    mapping = {}
    masks = [sum(1 << mapping.setdefault(key,len(mapping)) for key in b.blocks(side)) for b in boxes]
    def union(row,skip=-1):
        merged = 0
        for i in row:
            if i != skip:
                merged |= masks[i]
        return merged
    result = min(candidates, key=lambda rows: sum(union(row).bit_count() for row in rows))
    for _ in range(passes):
        costs = [union(row).bit_count() for row in result]
        reduced = [[union(row,j) for j in row] for row in result]
        gain, winner = 0, None
        for i, first in enumerate(result):
            for h,second in enumerate(result[:i]):
                before = costs[i]+costs[h]
                for k, j in enumerate(first):
                    keep = reduced[i][k]
                    for m, z in enumerate(second):
                        saved = before-(keep | masks[z]).bit_count()-(reduced[h][m] | masks[j]).bit_count()
                        if saved > gain:
                            gain, winner = saved, (first,k,second,m)
        if not winner:
            break
        row,k,col,m = winner
        row[k],col[m] = col[m],row[k]
    return result


def read_villa(volume, boxes, order):
    """Execute a reusable schedule through Villa. Yield original IDs with their CT arrays."""
    from vesuvius.ink_detection.volume_io import read_bboxes_with_padding
    if sorted(i for group in order for i in group) != list(range(len(boxes))):
        raise ValueError("schedule must visit each example once")
    for group in order:
        selected = [boxes[i] for i in group]
        bounds = [(0,b.y,b.x,volume.shape[0],b.y+b.h,b.x+b.w) for b in selected]
        views = read_bboxes_with_padding(volume,bounds)
        for i,(image,_) in zip(group,views,strict=True):
            yield i,image


def pooled_tiles(block_reader, boxes, z0, groups=24, side=128, factor=4):
    """Fetch each needed native depth block once and distribute pooled XY slices."""
    if min(groups,side,factor) <= 0 or z0 < 0:
        raise ValueError("invalid depth or tile size")
    outputs = [np.zeros((groups,b.h,b.w),np.uint8) for b in boxes]
    jobs = {}
    for i,b in enumerate(boxes):
        for key in b.blocks(side):
            jobs.setdefault(key, []).append(i)
    for (y,x), requests in jobs.items():
        tile = block_reader(y,x)
        if tile.dtype != np.uint8 or tile.shape[1:] != (side,side) or len(tile) < z0+groups*factor:
            raise ValueError("expected complete registered uint8 source blocks")
        slab = tile[z0:z0+groups*factor].reshape(groups,factor,side,side)
        pooled = np.rint(slab.mean(1)).astype(np.uint8)
        for i in requests:
            b = boxes[i]
            a,c = max(y,b.y),max(x,b.x)
            h,w = min(y+side,b.y+b.h)-a,min(x+side,b.x+b.w)-c
            outputs[i][:,a-b.y:a-b.y+h,c-b.x:c-b.x+w] = pooled[:,a-y:a-y+h,c-x:c-x+w]
    return outputs


def pack(bank, destination, side=32):
    """Freeze a trusted local bank. Keep the smaller of two complete lossless ZIP layouts."""
    if not bank.boxes or side < 1:
        raise ValueError("empty bank or invalid side")
    path = Path(destination)
    if path.exists():
        raise FileExistsError(path)
    meta = dict(shape=list(bank.shape), depth=bank.depth, role=bank.role,
                boxes=[astuple(b) for b in bank.boxes])
    aligned = all(all(v % side == 0 for v in astuple(b)) for b in bank.boxes)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        def encode(tile_side):
            target = Path(tmp)/str(tile_side)
            token, used = None, set()
            with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=1) as out:
                for i,b in enumerate(bank.boxes):
                    states, revision = bank.snapshot(b)
                    if token is not None and revision != token:
                        raise ValueError("stop editing while freezing the bank")
                    token = revision
                    data = np.concatenate((bank[i]["image"], states[None]))
                    if tile_side == 0:
                        out.writestr(str(i), data.tobytes())
                    else:
                        for y,x in b.blocks(tile_side):
                            if (y,x) in used:
                                continue
                            used.add((y,x))
                            a,c = y-b.y,x-b.x
                            out.writestr(f"{y}-{x}", data[:,a:a+tile_side,c:c+tile_side].tobytes())
                out.writestr("index.json", json.dumps(dict(meta, side=tile_side, revision=token)))
            return target,token
        whole, rev = encode(0)
        sizes = dict(independent=whole.stat().st_size)
        choice = "independent"
        selected = whole
        if aligned:
            tiles, token = encode(side)
            if token != rev:
                raise ValueError("bank changed between layouts")
            sizes["tiles"] = tiles.stat().st_size
            if sizes["tiles"] < sizes["independent"]:
                selected, choice = tiles, "tiles"
        # Link only a completed archive on this filesystem. Never clobber an existing output.
        import os
        os.link(selected,path)
    return dict(**sizes, layout=choice, saved_bytes=path.stat().st_size)


class FrozenBank:
    """Read-only random access. Use only archives produced by a trusted local pack call."""
    def __init__(self,path):
        self.path = Path(path)
        with ZipFile(path) as f:
            meta = json.loads(f.read("index.json"))
        self.shape = tuple(meta["shape"])
        self.depth, self.side = meta["depth"], meta["side"]
        self.revision, self.role = meta["revision"], meta["role"]
        self.boxes = [Box(*row) for row in meta["boxes"]]
        self.reciprocal = weights(self.boxes,np.ones(self.shape,bool))

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self,i):
        b = self.boxes[i]
        if i < 0:
            i += len(self)
        s = self.side
        with ZipFile(self.path) as f:
            if s:
                a = np.empty((self.depth+1,b.h,b.w), np.uint8)
                for y,x in b.blocks(s):
                    r,c = y-b.y,x-b.x
                    a[:,r:r+s,c:c+s] = np.frombuffer(f.read(f"{y}-{x}"),"u1").reshape(-1,s,s)
            else:
                a = np.frombuffer(f.read(str(i)),"u1").reshape(self.depth+1,b.h,b.w).copy()
        return dict(image=a[:-1],ink=a[-1]==2,weight=self.reciprocal[b.roi]*(a[-1]!=0))
