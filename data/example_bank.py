"""An overlapping ink example bank. Python, NumPy and SciPy. Torch is optional."""

import argparse
from contextlib import closing
from dataclasses import astuple
import json
from pathlib import Path
import sqlite3

import numpy as np
from select_ink import Box, controls, cover, density, grid, isolate, represent, weights


def _tiles(b, side, shape):
    for y, x in b.blocks(side):
        h, w = min(side, shape[0]-y), min(side, shape[1]-x)
        a, c = max(y, b.y), max(x, b.x)
        e, f = min(y+h, b.y+b.h), min(x+w, b.x+b.w)
        yield ((y, x), (h, w), np.s_[a-y:e-y, c-x:f-x], np.s_[a-b.y:e-b.y, c-b.x:f-b.x])


def create(path, volume, boxes, ink, valid, *, side=64, role="review"):
    """D09. Store one CT tile per address. Erase unsampled cells, even in edge tiles."""
    if not boxes or side <= 0 or role not in ("train", "review"):
        raise ValueError("need a positive side, a known role and at least one example")
    if len(volume.shape) != 3 or volume.dtype != np.uint8 or volume.shape[1:] != ink.shape or ink.shape != valid.shape:
        raise ValueError("expected uint8 ZYX and co-registered YX masks")
    reciprocal = weights(boxes, np.ones(ink.shape, bool))
    blocks = sorted({key for b in boxes for key in b.blocks(side)})
    path = Path(path)
    path.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE info(version, depth, height, width, side, role);
                CREATE TABLE examples(y, x, h, w);
                CREATE TABLE ct(y, x, pixels BLOB, PRIMARY KEY(y,x));
                CREATE TABLE masks(y, x, states BLOB, PRIMARY KEY(y,x));
            """)
            db.execute("INSERT INTO info VALUES (1,?,?,?,?,?)", (*map(int, volume.shape), side, role))
            db.executemany("INSERT INTO examples VALUES (?,?,?,?)", [tuple(map(int, astuple(b))) for b in boxes])
            for y, x in blocks:
                r = np.s_[y:y+side, x:x+side]
                sampled = reciprocal[r] > 0
                state = np.where(sampled & (valid[r] > 0), 1+(ink[r] > 0), 0).astype("u1")
                pixels = np.where(sampled, volume[(slice(None), *r)], np.uint8(0))
                db.execute("INSERT INTO ct VALUES (?,?,?)", (y, x, pixels.tobytes()))
                db.execute("INSERT INTO masks VALUES (?,?,?)", (y, x, state.tobytes()))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return Bank(path)


class Bank:
    """Map-style dataset for a PyTorch DataLoader, or plain Python iteration."""
    def __init__(self, path):
        self.path = Path(path).resolve().as_uri()
        with closing(self._open()) as db:
            v, self.depth, h, w, self.side, self.role = db.execute("SELECT * FROM info").fetchone()
            if v != 1:
                raise ValueError("unsupported schema")
            self.shape = (h, w)
            self.boxes = [Box(*r) for r in db.execute("SELECT * FROM examples ORDER BY rowid")]
        self.reciprocal = weights(self.boxes, np.ones(self.shape, bool))

    def _open(self, mode="ro"):
        return sqlite3.connect(self.path + "?mode=" + mode, uri=True)

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, i):
        b = self.boxes[i]
        ct = np.empty((self.depth, b.h, b.w), np.uint8)
        state = np.empty((b.h, b.w), np.uint8)
        # One snapshot per example, also during a multi-tile annotation update.
        with closing(self._open()) as db:
            db.execute("BEGIN")
            for key, shape, src, dst in _tiles(b, self.side, self.shape):
                pixels, labels = db.execute(
                    "SELECT pixels, states FROM ct JOIN masks USING(y,x) WHERE y=? AND x=?", key
                ).fetchone()
                tile = np.frombuffer(pixels, "u1").reshape(self.depth, *shape)
                ct[(slice(None), *dst)] = tile[(slice(None), *src)]
                state[dst] = np.frombuffer(labels, "u1").reshape(shape)[src]
        return {"image": ct, "ink": state == 2, "weight": self.reciprocal[b.roi] * (state != 0)}

    def _check_edit_area(self, box):
        box.check(self.shape)
        if not (self.reciprocal[box.roi] > 0).all():
            raise ValueError("edit extends beyond the sampled area")

    def snapshot(self, box):
        """Read a ternary region and a bank-wide edit counter in one transaction."""
        self._check_edit_area(box)
        states = np.empty((box.h, box.w), np.uint8)
        with closing(self._open()) as db:
            db.execute("BEGIN")
            revision, = db.execute("PRAGMA user_version").fetchone()
            for key, shape, src, dst in _tiles(box, self.side, self.shape):
                raw, = db.execute("SELECT states FROM masks WHERE y=? AND x=?", key).fetchone()
                states[dst] = np.frombuffer(raw, "u1").reshape(shape)[src]
        return states, revision

    def revise(self, box, before, after, *, revision=None):
        """D10. Atomically replace one region. 0 ignore, 1 background, 2 ink."""
        self._check_edit_area(box)
        for mask in (before, after):
            if mask.shape != (box.h, box.w) or not np.isin(mask, [0, 1, 2]).all():
                raise ValueError("expect a ternary mask matching the edit box")
        with closing(self._open("rw")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current, = db.execute("PRAGMA user_version").fetchone()
            if revision is not None and revision != current:
                raise ValueError("revision conflict")
            if not 0 <= current < 2**31 - 1:
                raise OverflowError("revision counter exhausted")
            for key, shape, dst, src in _tiles(box, self.side, self.shape):
                raw, = db.execute("SELECT states FROM masks WHERE y=? AND x=?", key).fetchone()
                tile = np.frombuffer(raw, "u1").reshape(shape).copy()
                if not np.array_equal(tile[dst], before[src]):
                    raise ValueError("annotation conflict")
                tile[dst] = after[src]
                db.execute("UPDATE masks SET states=? WHERE y=? AND x=?", (tile.tobytes(), *key))
            db.execute(f"PRAGMA user_version={current+1}")


def select(folder, output, *, role, size=128, stride=32, budget=12, margin=16, tile_side=64,
           policy="coverage", pair=False, min_ink=0.1, min_support=0.8):
    def array(name):
        return np.load(Path(folder)/(name+".npy"), mmap_mode="r", allow_pickle=False)

    volume, ink, sup, reserved = map(array, ("pooled", "inklabels", "supervision", "validation"))
    if ink.shape != sup.shape or ink.shape != reserved.shape or volume.shape[1:] != ink.shape:
        raise ValueError("source geometry mismatch")
    boxes = grid(ink.shape, size, stride)
    valid = sup > 0
    if role == "train":
        boxes = isolate(boxes, reserved, margin)
        valid &= reserved == 0
    pool = density(boxes, ink, valid, min_ink=min_ink, min_support=min_support)
    target = valid & (ink > 0)
    if policy == "regions":
        examples = represent(pool, target, budget)
    elif policy == "coverage":
        examples = cover(pool, target, budget)
    else:
        raise ValueError("unknown policy")
    if not examples:
        raise ValueError("no eligible positives for this split and budget")
    if pair:
        examples += controls(volume, boxes, examples, ink, valid)
    return create(output, volume, examples, ink, valid, side=tile_side, role=role)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--role", choices=["train", "review"], required=True)
    parser.add_argument("--policy", choices=["regions", "coverage"], default="coverage")
    parser.add_argument("--pair", action="store_true", help="append one CT-matched negative per positive")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--tile-side", type=int, default=64, help="SQLite tile side in pixels")
    parser.add_argument("--margin", type=int, default=16)
    parser.add_argument("--min-ink", type=float, default=0.1)
    parser.add_argument("--min-support", type=float, default=0.8)
    bank = select(**vars(parser.parse_args()))
    print(json.dumps({"role": bank.role, "examples": len(bank), "boxes_yxhw": list(map(astuple, bank.boxes))}))


if __name__ == "__main__":
    main()
