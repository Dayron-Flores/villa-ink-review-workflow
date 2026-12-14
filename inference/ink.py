"""Combine registered ink predictions and prepare them for inspection."""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import tifffile as tif
from scipy import ndimage, optimize


@contextmanager
def publish(folder):
    """Expose the complete result together. Assumes a single writer."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        tmp = Path(scratch) / 'result'
        tmp.mkdir()
        yield tmp
        tmp.rename(folder)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def table(path, rows, columns):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def integer(value, low=1):
    if type(value) is not int or value < low:
        raise ValueError(f'Expected an integer >= {low}')
    return value


def read(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        a = np.load(path, mmap_mode='r', allow_pickle=False)
    elif path.suffix.lower() in ('.tif', '.tiff'):
        with tif.TiffFile(path) as f:
            if len(f.pages) != 1 or len(f.pages[0].shape) != 2:
                raise ValueError('Expected one grayscale TIFF plane')
            if f.pages[0].tags.valueof('Orientation', 1) != 1:
                raise ValueError('Only top-left TIFF orientation is supported')
        try:
            a = tif.memmap(path, mode='r', page=0)
        except ValueError:
            a = tif.imread(path, key=0)
    else:
        raise ValueError('Use .npy or .tif[f]')
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'buif':
        raise ValueError('Expected a non-empty 2-D scalar raster')
    return a


def binary(a, shape):
    if a.shape != shape or not np.isin(a, (0, 1, 255)).all():
        raise ValueError('Expected a registered binary mask with values 0, 1 or 255')
    return a != 0


def decode(a, scale):
    """Normalize once using an explicit scale. NaN denotes an abstention."""
    if type(scale) is not int or scale not in (1, 255, 65535):
        raise ValueError('Scale must be 1, 255 or 65535')
    if (a < 0).any() or (a > scale).any():
        raise ValueError('Values outside declared scale')
    return a.astype(np.float64) / scale


def ramp(start, size, extent, positions, fade):
    """Distance from interior tile boundaries in native pixels."""
    if not fade:
        return np.ones(len(positions))
    d = np.full(len(positions), fade, dtype=np.float64)
    if start:
        d = np.minimum(d, positions - start + 1)
    if start + size != extent:
        d = np.minimum(d, start + size - positions)
    return d / fade


def recipe(path):
    spec = json.loads(path.read_text())
    if set(spec) - {'shape', 'sources', 'quorum', 'feather'}:
        raise ValueError('Unknown recipe option')
    shape = tuple(integer(n) for n in spec['shape'])
    sources = spec['sources']
    if len(shape) != 2 or not 1 <= len(sources) <= 65535:
        raise ValueError('Specify YX shape and 1 to 65535 sources')
    quorum = integer(spec.get('quorum', 1))
    fade = integer(spec.get('feather', 0), 0)
    if quorum > len(sources):
        raise ValueError('Quorum exceeds source count')
    models = {}
    for entry in sources:
        name = entry['name']
        if not isinstance(name, str) or not name.strip() or name in models:
            raise ValueError('Supply unique, nonempty source names')
        if set(entry) - {'name', 'tiles', 'weight', 'scale'}:
            raise ValueError('Unknown source option')
        weight = float(entry.get('weight', 1))
        if not 1e-12 <= weight <= 1e12 or not entry['tiles']:
            raise ValueError('Expected a positive weight within [1e-12, 1e12] and tiles')
        tiles = []
        for tile in entry['tiles']:
            if set(tile) - {'path', 'offset', 'mask'}:
                raise ValueError('Unknown tile option')
            y, x = [integer(i, 0) for i in tile.get('offset', [0, 0])]
            a = read(path.parent / tile['path'])
            h, w = a.shape
            if y + h > shape[0] or x + w > shape[1]:
                raise ValueError('Tile outside requested canvas')
            mask = read(path.parent / tile['mask']) if 'mask' in tile else None
            if mask is not None and mask.shape != a.shape:
                raise ValueError('Mask shape mismatch')
            tiles.append((y, x, a, mask))
        models[name] = (weight, entry['scale'], tiles)
    return shape, models, quorum, fade


def combine_band(shape, models, quorum, fade, top, end):
    """Blend each source internally before using its reliability weight."""
    size = (end - top, shape[1])
    count = np.zeros(size, dtype='uint16')
    positive = np.zeros_like(count)
    total, mass, center, variance = np.zeros((4, *size), dtype=np.float64)
    for weight, scale, tiles in models.values():
        summed, coverage = np.zeros((2, *size), dtype=np.float64)
        for y, x, a, mask in tiles:
            h, w = a.shape
            lo, hi = max(y, top), min(y+h, end)
            if hi <= lo:
                continue
            src = slice(lo-y, hi-y)
            dst = np.s_[lo-top:hi-top, x:x+w]
            p = decode(a[src], scale)
            valid = np.isfinite(p)
            if mask is not None:
                valid &= binary(mask[src], p.shape)
            fy = ramp(y, h, shape[0], np.arange(lo, hi), fade)
            fx = ramp(x, w, shape[1], np.arange(x, x+w), fade)
            f = valid * fy[:, None] * fx[None, :]
            summed[dst] += np.where(valid, p, 0) * f
            coverage[dst] += f
        observed = coverage > 0
        np.divide(summed, coverage, out=summed, where=observed)
        count += observed
        positive += observed & (summed >= 0.5)
        w = weight * observed
        total += summed * w
        mass += w
        # Weighted Welford variance avoids cancellation near unanimity.
        delta = summed - center
        center += delta * np.divide(w, mass, out=np.zeros_like(w), where=observed)
        variance += w * delta * (summed - center)
    eligible = count >= quorum
    p = np.divide(total, mass, out=np.full(size, np.nan), where=eligible)
    spread = np.divide(variance, mass, out=np.full(size, np.nan),
                       where=eligible & (count >= 2))
    clash = np.where((positive > 0) & (positive < count), 255, 0).astype('u1')
    clash[~eligible | (count < 2)] = 127
    return p.astype('f4'), count, np.sqrt(np.maximum(0, spread)).astype('f4'), clash


def learn(config, labels, supervision, output, ridge=0.001):
    """Fit nonnegative source weights on fully observed calibration pixels."""
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError('Ridge penalty must be finite and nonnegative')
    shape, models, _, fade = recipe(Path(config))
    y = binary(read(labels), shape)
    observed = binary(read(supervision), shape)
    if len(models) < 2:
        raise ValueError('Need at least two sources')
    # Accumulate sufficient statistics by row, avoiding a full prediction stack.
    k = len(models)
    gram = np.zeros((k, k))
    count = positives = 0
    for top in range(0, shape[0], 128):
        end = min(shape[0], top+128)
        band = np.stack([combine_band(shape, {name: item}, 1, fade, top, end)[0]
                         for name, item in models.items()])
        use = observed[top:end] & np.isfinite(band).all(axis=0)
        truth = y[top:end][use]
        err = band[:, use].astype(np.float64) - truth
        gram += err @ err.T
        count += len(truth)
        positives += int(truth.sum())
    if not 0 < positives < count:
        raise ValueError('Need both classes in common support')
    gram /= count
    uniform = np.full(k, 1/k)
    objective = gram + np.eye(k) * ridge
    result = optimize.minimize(lambda w: w @ objective @ w, uniform,
        jac=lambda w: 2 * objective @ w, method='SLSQP',
        bounds=[(1e-8, 1.0)] * k,
        constraints=[dict(type='eq', fun=lambda w: w.sum()-1, jac=lambda w: np.ones(k))],
        options={'ftol': 1e-13, 'maxiter': 500})
    if not result.success:
        raise ValueError(result.message)
    w = result.x / result.x.sum()
    with publish(output) as out:
        write_json(out / 'weights.json', dict(weights=dict(zip(models, w.tolist())),
                   supervised=count, positives=positives, ridge=ridge, feather=fade,
                   equal_brier=float(uniform @ gram @ uniform), brier=float(w @ gram @ w)))


def fuse(config, output, rows=256, weights=None):
    """Combine source tiles into probability, support and disagreement TIFFs."""
    shape, models, quorum, fade = recipe(Path(config))
    if weights is not None:
        profile = json.loads(Path(weights).read_text())
        factors = profile['weights']
        if set(factors) != set(models) or profile['feather'] != fade:
            raise ValueError('Profile does not match model names or feather width')
        for name, factor in factors.items():
            if not 1e-12 <= factor <= 1e12:
                raise ValueError('Invalid profile weight')
            models[name] = (factor, *models[name][1:])
    with publish(output) as out:
        targets = [tif.memmap(out / (name + '.tif'), shape=shape, dtype=kind,
                              photometric='minisblack', bigtiff=True)
                   for name, kind in [('probability', 'f4'), ('sources', 'u2'),
                                      ('disagreement', 'f4'), ('split', 'u1')]]
        valid = 0
        for y in range(0, shape[0], integer(rows)):
            end = min(shape[0], y+rows)
            band = combine_band(shape, models, quorum, fade, y, end)
            valid += int(np.isfinite(band[0]).sum())
            for dest, array in zip(targets, band):
                dest[y:end] = array
        for dest in targets:
            dest.flush()
        del dest, targets
        write_json(out / 'summary.json', dict(shape=shape, valid_pixels=valid,
                   quorum=quorum, feather=fade,
                   weights={k: v[0] for k, v in models.items()}))


def pyramid(probability, output, levels=4):
    """Export a native-resolution probability TIFF with masked SubIFDs."""
    p = read(probability)
    if integer(levels) > (max(p.shape)-1).bit_length():
        raise ValueError('Too many reduction levels for this canvas')
    with publish(output) as out, tif.TiffWriter(out / 'pyramid.tif', bigtiff=True) as f:
        # Keep each native pixel's mass through odd edges and holes.
        values = decode(p, 1)
        n = np.isfinite(values).astype(np.uint64)
        sums = np.nan_to_num(values, copy=False)
        for level in range(levels+1):
            avg = np.divide(sums, n, out=np.full_like(sums, np.nan), where=n > 0)
            params = {'subifds': levels} if not level else {'subfiletype': 1}
            f.write(avg.astype('f4'), tile=(256, 256), photometric='minisblack',
                    compression='deflate', metadata=None, **params)
            if level < levels:
                def halve(a):
                    pairs = np.add.reduceat(a, np.arange(0, a.shape[0], 2), axis=0)
                    return np.add.reduceat(pairs, np.arange(0, a.shape[1], 2), axis=1)
                sums, n = halve(sums), halve(n)


def queue(disagreement, output, side=128, limit=10, minimum=0.8):
    """Rank disjoint review windows without consulting ink labels."""
    size = integer(side)
    if not 0 < minimum <= 1:
        raise ValueError('Invalid minimum supported fraction')
    spread = read(disagreement)
    windows = []
    for y in range(0, spread.shape[0], size):
        for x in range(0, spread.shape[1], size):
            a = decode(spread[y:y+size, x:x+size], 1)
            n = int(np.isfinite(a).sum())
            if n >= minimum * size * size:
                windows.append(dict(y0=y, x0=x, y1=y+a.shape[0], x1=x+a.shape[1],
                                    support=n, score=float(np.nanmean(a))))
    ordered = sorted(windows, key=lambda r: (-r['score'], r['y0'], r['x0']))
    with publish(output) as out:
        table(out / 'review.csv', ordered[:integer(limit)],
              ['y0', 'x0', 'y1', 'x1', 'support', 'score'])


def fit(probability, labels, supervision, output):
    """Choose one F1 threshold with ties grouped, favoring higher cutoffs."""
    p = decode(read(probability), 1)
    use = binary(read(supervision), p.shape) & np.isfinite(p)
    y = binary(read(labels), p.shape)[use]
    if not y.any() or y.all():
        raise ValueError('Need both supervised classes for threshold fitting')
    v = p[use]
    order = np.argsort(-v)
    scores = v[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(y)-1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    f1 = 2*tp / (y.sum()+ends+1)
    best = int(f1.argmax())
    with publish(output) as out:
        write_json(out / 'cutoff.json', dict(threshold=float(scores[ends[best]]),
                   f1=float(f1[best]), supervised=int(len(y)), positives=int(y.sum())))


def trace(probability, output, threshold=0.5, grow=None, area=1, profile=None):
    """Hysteresis segmentation with whole-image 8-connected components."""
    if profile is not None:
        threshold = json.loads(Path(profile).read_text())['threshold']
    if grow is None:
        grow = threshold
    if not 0 <= grow <= threshold <= 1:
        raise ValueError('Require 0 <= grow <= threshold <= 1')
    p = decode(read(probability), 1)
    labels, number = ndimage.label(p >= grow, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=number+1)
    seeds = np.bincount(labels[p >= threshold], minlength=number+1)
    keep = (seeds > 0) & (sizes >= integer(area))
    keep[0] = False
    boxes = ndimage.find_objects(labels)
    result = []
    for key in np.flatnonzero(keep):
        y, x = boxes[key-1]
        result.append(dict(id=key, pixels=sizes[key], seeds=seeds[key], y0=y.start,
                           x0=x.start, y1=y.stop, x1=x.stop))
    with publish(output) as out:
        tif.imwrite(out / 'ink.tif', keep[labels].astype('u1')*255, compression='deflate')
        tif.imwrite(out / 'regions.tif', np.where(keep[labels], labels, 0),
                    compression='deflate')
        table(out / 'regions.csv', result, ['id', 'pixels', 'seeds', 'y0','x0','y1','x1'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(fn, *paths):
        p = commands.add_parser(fn.__name__, help=fn.__doc__)
        p.set_defaults(fn=fn)
        for key in (*paths, 'output'):
            p.add_argument(key, type=Path)
        return p

    f = command(fuse, 'config')
    f.add_argument('--rows', type=int, default=256)
    f.add_argument('--weights', type=Path)
    command(learn, 'config', 'labels', 'supervision').add_argument(
        '--ridge', type=float, default=0.001)
    command(pyramid, 'probability').add_argument('--levels', type=int, default=4)
    q = command(queue, 'disagreement')
    q.add_argument('--side', type=int, default=128)
    q.add_argument('--limit', type=int, default=10)
    q.add_argument('--minimum', type=float, default=0.8)
    command(fit, 'probability', 'labels', 'supervision')
    t = command(trace, 'probability')
    group = t.add_mutually_exclusive_group()
    group.add_argument('--threshold', type=float, default=0.5)
    group.add_argument('--profile', type=Path)
    t.add_argument('--grow', type=float)
    t.add_argument('--area', type=int, default=1)
    args = vars(parser.parse_args())
    args.pop('fn')(**args)


if __name__ == '__main__':
    main()
