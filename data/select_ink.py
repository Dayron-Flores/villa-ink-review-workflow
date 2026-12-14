"""Spatial sampling of flat CT crops. Eager masks, lazy CT reads. YX throughout."""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True, order=True)
class Box:
    y: int
    x: int
    h: int
    w: int

    def __post_init__(self):
        if min(self.y, self.x) < 0 or min(self.h, self.w) < 1:
            raise ValueError("expected nonnegative origin and positive size")

    @property
    def roi(self):
        return np.s_[self.y:self.y+self.h, self.x:self.x+self.w]

    def check(self, shape):
        if self.y+self.h > shape[0] or self.x+self.w > shape[1]:
            raise ValueError("box outside source")

    def blocks(self, side):
        for y in range(self.y//side*side, self.y+self.h, side):
            for x in range(self.x//side*side, self.x+self.w, side):
                yield y, x


def grid(shape, size=128, stride=32):
    """Full windows, with the last one anchored against each edge."""
    def axis(n):
        if not (0 < stride <= size <= n):
            raise ValueError("require 0 < stride <= size <= both source sides")
        return [*range(0, n-size, stride), n-size]

    return [Box(y, x, size, size) for y in axis(shape[0]) for x in axis(shape[1])]


def _sums(field, boxes):
    # Signed integral image for constant-time rectangular queries.
    a = np.asarray(field)
    if a.ndim != 2:
        raise ValueError("expected a YX image")
    for b in boxes:
        b.check(a.shape)
    p = np.pad(a.astype(np.float64), ((1, 0), (1, 0)))
    p.cumsum(axis=0, out=p)
    p.cumsum(axis=1, out=p)
    return np.array([p[b.y+b.h, b.x+b.w] + p[b.y, b.x] -
                     p[b.y+b.h, b.x] - p[b.y, b.x+b.w] for b in boxes])


def density(boxes, ink, valid, *, min_support=0.8, min_ink=0.1):
    """D01. Fractions use the entire box as denominator. Zero support never passes."""
    if ink.shape != valid.shape or not 0 <= min_support <= 1 or not 0 <= min_ink <= 1:
        raise ValueError("check masks and fractions")
    area = np.array([b.h*b.w for b in boxes])
    n = _sums(valid > 0, boxes)
    f = _sums((ink > 0) & (valid > 0), boxes)
    keep = (n > 0) & (n >= area*min_support) & (f >= area*min_ink)
    return [b for b, ok in zip(boxes, keep) if ok]


def isolate(boxes, reserved, margin=0):
    """D02. Reject boxes touching reserved pixels even within an external halo."""
    h, w = reserved.shape
    if margin < 0:
        raise ValueError("negative margin")
    expanded = []
    for b in boxes:
        b.check(reserved.shape)
        y, x = max(b.y-margin, 0), max(b.x-margin, 0)
        expanded.append(Box(y, x, min(h, b.y+b.h+margin)-y, min(w, b.x+b.w+margin)-x))
    counts = _sums(reserved > 0, expanded)
    return [b for b, n in zip(boxes, counts) if n == 0]


def cover(boxes, target, budget):
    """D03. Maximize marginal target pixels. Stop once all gains are zero."""
    if budget < 0:
        raise ValueError("negative budget")
    remaining = np.asarray(target) > 0
    selected = []
    for _ in range(min(budget, len(boxes))):
        scores = _sums(remaining, boxes)
        i = int(scores.argmax())
        if not scores[i]:
            break
        selected.append(boxes[i])
        remaining[boxes[i].roi] = False
    return selected


def represent(boxes, target, budget):
    """D04. Pick one high-support example for each 8-connected region, smallest first."""
    if budget < 0:
        raise ValueError("negative budget")
    labels, _ = ndimage.label(target > 0, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    best, seen, chosen = {}, set(), []
    for box in boxes:
        box.check(labels.shape)
        ids, counts = np.unique(labels[box.roi], return_counts=True)
        for k, count in zip(ids, counts):
            if k and (k not in best or count > best[k][0]):
                best[k] = (count, box)
    for k in sorted(best, key=lambda a: (sizes[a], a)):
        if len(chosen) == budget:
            break
        if k not in seen:
            b = best[k][1]
            chosen.append(b)
            seen.update(np.unique(labels[b.roi]))
    return chosen


def controls(volume, boxes, anchors, ink, valid):
    """D05. Distinct, fully labeled negatives matched by the raw mean CT profile."""
    if volume.shape[1:] != ink.shape or valid.shape != ink.shape or not anchors:
        raise ValueError("need matching arrays and positive anchors")
    candidates = list(dict.fromkeys(isolate(boxes, (valid == 0) | (ink > 0))))
    if len(candidates) < len(anchors):
        raise ValueError("insufficient fully labeled negatives")
    for a in anchors:
        a.check(ink.shape)
        if not np.any((ink[a.roi] > 0) & (valid[a.roi] > 0)):
            raise ValueError("anchor has no supervised ink")
    all_boxes = [*anchors, *candidates]
    areas = np.array([b.h*b.w for b in all_boxes])
    profiles = np.stack([_sums(layer, all_boxes)/areas for layer in volume], axis=1)
    n = len(anchors)
    cost = np.linalg.norm(profiles[:n, None, :] - profiles[None, n:, :], axis=2)
    _, match = linear_sum_assignment(cost)
    return [candidates[j] for j in match]


def weights(boxes, valid):
    """D06. Reciprocal visit count. Sum each example's slice for a full pass."""
    counts = np.zeros(valid.shape, dtype=np.int64)
    for b in boxes:
        b.check(valid.shape)
        counts[b.roi] += 1
    return np.divide(1.0, counts, out=np.zeros(valid.shape, dtype=np.float64),
                     where=(counts > 0) & (valid > 0))


def interior_weights(boxes, valid, *, halo):
    """Score only predictions whose complete spatial context lies inside the input."""
    if not isinstance(halo, int) or halo < 0:
        raise ValueError("halo must be a nonnegative pixel count")
    centers = []
    for b in boxes:
        b.check(valid.shape)
        if min(b.h, b.w) <= 2*halo:
            raise ValueError("no valid output left after trimming the context")
        centers.append(Box(b.y+halo, b.x+halo, b.h-2*halo, b.w-2*halo))
    return centers, weights(centers, valid)


def pooled_window(native, box, z0, groups, factor=4):
    """D07. Read only the requested ZYX cells. Integer means use ties to even."""
    box.check(native.shape[1:])
    if native.dtype != np.uint8 or z0 < 0 or min(groups, factor) <= 0 or z0+groups*factor > native.shape[0]:
        raise ValueError("expected uint8 CT and complete depth groups")
    out = np.empty((groups, box.h, box.w), np.uint8)
    for k in range(groups):
        start = z0+k*factor
        slab = native[(slice(start, start+factor), *box.roi)]
        out[k] = np.rint(slab.mean(axis=0))
    return out


def plan(boxes, side=128, capacity=8):
    """D08. Greedy shared-block reads with a fixed maximum batch size."""
    if min(capacity, side) <= 0:
        raise ValueError("size and capacity must be positive")
    pending = {i: set(b.blocks(side)) for i, b in enumerate(boxes)}
    while pending:
        batch, live = [], set()
        while pending and len(batch) < capacity:
            i = min(pending, key=lambda j: len(pending[j] - live))
            batch.append(i)
            live.update(pending.pop(i))
        yield batch


def read_batch(volume, boxes, side=128):
    """Materialize one batch. Only one source block is live at a time."""
    if side <= 0:
        raise ValueError("block side must be positive")
    jobs, outputs = {}, []
    for b in boxes:
        b.check(volume.shape[1:])
        dst = np.empty((volume.shape[0], b.h, b.w), volume.dtype)
        outputs.append(dst)
        for key in b.blocks(side):
            jobs.setdefault(key, []).append((b, dst))
    for (y, x), requests in jobs.items():
        tile = volume[:, y:y+side, x:x+side]
        for b, out in requests:
            a, c = max(y, b.y), max(x, b.x)
            h, w = min(y+side, b.y+b.h)-a, min(x+side, b.x+b.w)-c
            out[:, a-b.y:a-b.y+h, c-b.x:c-b.x+w] = tile[:, a-y:a-y+h, c-x:c-x+w]
        del tile
    return outputs
