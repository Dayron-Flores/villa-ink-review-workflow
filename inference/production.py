"""Reconcile connected ink components across row bands and export selectable SVG."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile as tif

import ink


def mapped(path):
    """Require a map on disk to avoid decoding a compressed input in full."""
    path = Path(path)
    if path.suffix.lower() in ('.tif', '.tiff'):
        with tif.TiffFile(path) as f:
            if len(f.pages) != 1 or f.pages[0].tags.valueof('Orientation', 1) != 1:
                raise ValueError('Expected a single top-left TIFF plane')
        try:
            a = tif.memmap(path, mode='r', page=0)
        except ValueError as exc:
            raise ValueError('Use an uncompressed, memory-mappable TIFF or NPY') from exc
    elif path.suffix.lower() == '.npy':
        a = np.load(path, mmap_mode='r', allow_pickle=False)
    else:
        raise ValueError('Expected TIFF or NPY')
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'buif':
        raise ValueError('Expected a non-empty scalar plane')
    return a


class Components:
    """Union by first native pixel. Save local areas and half-open bounding boxes."""

    def __init__(self):
        self.parents = [0]
        self.geometry = [None]

    def find(self, key):
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a,b)] = min(a,b)

    def add_band(self, labels, top, previous):
        offset = len(self.parents)-1
        counts = np.bincount(labels.ravel())
        n = len(counts)-1
        if n + offset > np.iinfo(np.int32).max:
            raise OverflowError('Too many local components for int32 labels')
        self.parents.extend(range(offset+1, offset+1+n))
        for key, (y, x) in enumerate(ndimage.find_objects(labels), 1):
            self.geometry.append([int(counts[key]), top+y.start, x.start, top+y.stop, x.stop])
        labels[labels > 0] += offset
        if previous is not None:
            current = labels[0]
            # Every 8-connected path across this boundary contains one of these edges.
            for u, v in ((previous, current), (previous[1:], current[:-1]),
                         (previous[:-1], current[1:])):
                mask = (u != 0) & (v != 0)
                for a, b in zip(u[mask].tolist(), v[mask].tolist()):
                    self.join(a, b)

    def finalize(self, area):
        combined = {}
        roots = [self.find(k) for k in range(len(self.parents))]
        for key, root in enumerate(roots[1:], 1):
            n, y0, x0, y1, x1 = self.geometry[key]
            if root in combined:
                m, i, j, h, w = combined[root]
                combined[root] = (m+n, min(i,y0), min(j,x0), max(h,y1), max(w,x1))
            else:
                combined[root] = (n,y0,x0,y1,x1)
        ids = {0:0}
        rows = []
        for root, (n,y0,x0,y1,x1) in combined.items():
            if n < area:
                ids[root] = 0
            else:
                ids[root] = len(rows)+1
                rows.append(dict(id=ids[root], pixels=n, y0=y0, x0=x0, y1=y1, x1=x1))
        lut = np.array([ids[k] for k in roots], dtype=np.int32)
        return lut, rows, len(combined)


def regions(probability, output, rows=128, area=1, threshold=0.5):
    """Label globally connected foreground, filtering only after union."""
    p = mapped(probability)
    if not 0 <= threshold <= 1:
        raise ValueError('Expected a probability threshold in [0,1]')
    ink.integer(rows)
    ink.integer(area)
    with ink.publish(output) as out:
        ids = tif.memmap(out / 'regions.tif', shape=p.shape, dtype=np.int32,
                         bigtiff=True, photometric='minisblack')
        components = Components()
        previous = None
        for top in range(0, p.shape[0], rows):
            band = ink.decode(p[top:top+rows], 1)
            labels, _ = ndimage.label(band >= threshold, structure=np.ones((3,3)))
            components.add_band(labels, top, previous)
            previous = labels[-1].copy()
            ids[top:top+rows] = labels
            del labels, band
        lut, records, total = components.finalize(area)
        for top in range(0, p.shape[0], rows):
            ids[top:top+rows] = lut[ids[top:top+rows]]
        ids.flush()
        del ids
        ink.table(out / 'regions.csv', records, ['id','pixels','y0','x0','y1','x1'])
        ink.write_json(out / 'summary.json', dict(
            height=p.shape[0], width=p.shape[1], max_band_rows=min(rows,p.shape[0]),
            provisional=len(lut)-1, components=total, retained=len(records),
            min_area=area, threshold=threshold))


def overlay(labels, output):
    """Export one selectable SVG path per label, preserving every pixel edge."""
    a = mapped(labels)
    if a.dtype.kind not in 'ui':
        raise ValueError('Expected an unsigned or signed integer label map')
    paths = {}
    counts = {}
    for y, line in enumerate(a):
        if line.min() < 0:
            raise ValueError('Labels must be nonnegative')
        ends = np.flatnonzero(line[1:] != line[:-1])+1
        bounds = [0, *ends.tolist(), line.size]
        for x0, x1 in zip(bounds, bounds[1:]):
            key = int(line[x0])
            if key:
                paths.setdefault(key, []).append(f'M{x0} {y}H{x1}v1H{x0}Z')
                counts[key] = counts.get(key, 0) + (x1-x0)
    h, w = a.shape
    with ink.publish(output) as out:
        with (out / 'overlay.svg').open('w', encoding='utf-8', newline='\n') as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                    f'viewBox="0 0 {w} {h}" shape-rendering="crispEdges" fill="#087f82">\n')
            for key, parts in sorted(paths.items()):
                f.write(f'<path id="region-{key}" data-pixels="{counts[key]}" '
                        f'd="{"".join(parts)}"><title>Region {key}, {counts[key]} pixels</title></path>\n')
            f.write('</svg>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    label = commands.add_parser('regions', help=regions.__doc__)
    label.set_defaults(fn=regions)
    label.add_argument('probability', type=Path)
    label.add_argument('output', type=Path)
    label.add_argument('--rows', type=int, default=128)
    label.add_argument('--area', type=int, default=1)
    label.add_argument('--threshold', type=float, default=0.5)
    svg = commands.add_parser('overlay', help=overlay.__doc__)
    svg.set_defaults(fn=overlay)
    svg.add_argument('labels', type=Path)
    svg.add_argument('output', type=Path)
    args = vars(parser.parse_args())
    args.pop('fn')(**args)


if __name__ == '__main__':
    main()
