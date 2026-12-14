"""Cache depth intervals and rank binary changes before replacing a prediction map."""

import argparse
from pathlib import Path

import numpy as np
import tifffile as tif

import ink


def intervals(config, output, rows=128):
    """Write minimum and maximum float32 source maps in bounded row bands."""
    shape, models, quorum, fade = ink.recipe(Path(config))
    if len(models) < 2:
        raise ValueError('Comparing sensitivity requires two sources')
    ink.integer(rows)
    with ink.publish(output) as out:
        lo, hi = [tif.memmap(out / name, shape=shape, dtype='f4',
                              photometric='minisblack', bigtiff=True)
                  for name in ('lower.tif', 'upper.tif')]
        for top in range(0, shape[0], rows):
            end = min(shape[0], top+rows)
            size = (end-top, shape[1])
            lower = np.full(size, np.inf, dtype='f4')
            upper = np.full(size, -np.inf, dtype='f4')
            count = np.zeros(size, dtype='u2')
            for name, spec in models.items():
                p = ink.combine_band(shape, {name:spec}, 1, fade, top, end)[0]
                count += np.isfinite(p)
                np.fmin(lower,p,out=lower)
                np.fmax(upper,p,out=upper)
            invalid = count < max(quorum,2)
            lower[invalid] = upper[invalid] = np.nan
            lo[top:end],hi[top:end] = lower,upper
        lo.flush()
        hi.flush()
        del lo,hi
        ink.write_json(out/'sources.json', dict(sources=list(models), quorum=max(quorum,2),
                                                 shape=shape, feather=fade))


def states(lower, upper, threshold=.5):
    """Classify a finite range as below, split, or above the inclusive cutoff."""
    if lower.shape != upper.shape or lower.ndim!=2 or not 0 <= threshold <= 1:
        raise ValueError('Expected paired interval rasters and a threshold in [0,1]')
    a,b = ink.decode(lower,1),ink.decode(upper,1)
    if np.any(a>b) or not np.array_equal(np.isnan(a),np.isnan(b)):
        raise ValueError('Invalid probability interval')
    answer = np.full(a.shape,64,dtype='u1')
    answer[b<threshold] = 0
    answer[(a<threshold)&(b>=threshold)] = 127
    answer[a>=threshold] = 255
    return answer


def classify(cache, output, threshold=.5, rows=128):
    cache = Path(cache)
    lo,hi = ink.read(cache/'lower.tif'),ink.read(cache/'upper.tif')
    if lo.shape!=hi.shape:
        raise ValueError('Inconsistent cache shape')
    with ink.publish(output) as out:
        flags = tif.memmap(out/'state.tif',shape=lo.shape,dtype='u1',
                           photometric='minisblack',bigtiff=True)
        for y in range(0,lo.shape[0],ink.integer(rows)):
            flags[y:y+rows] = states(lo[y:y+rows],hi[y:y+rows],threshold)
        flags.flush()
        del flags


def migration(previous, candidate, output, support=None, threshold=.5, side=128, budget=8):
    """Select disjoint regions containing the most changes at a fixed cutoff."""
    old,new = ink.read(previous),ink.read(candidate)
    if old.shape != new.shape or not 0 <= threshold <= 1:
        raise ValueError('Use registered maps and a threshold in [0,1]')
    mask = None if support is None else ink.read(support)
    if mask is not None and mask.shape != old.shape:
        raise ValueError('Support shape mismatch')
    ink.integer(side)
    ink.integer(budget)
    candidates = []
    for y in range(0,old.shape[0],side):
        for x in range(0,old.shape[1],side):
            section = np.s_[y:y+side,x:x+side]
            a,b = ink.decode(old[section],1),ink.decode(new[section],1)
            use = np.isfinite(a)&np.isfinite(b)
            if mask is not None:
                use &= ink.binary(mask[section],a.shape)
            gained = int((use & (a<threshold) & (b>=threshold)).sum())
            lost = int((use & (a>=threshold) & (b<threshold)).sum())
            if gained+lost:
                candidates.append(dict(y0=y,x0=x,y1=y+a.shape[0],x1=x+a.shape[1],
                    changes=gained+lost,added=gained,removed=lost,eligible=int(use.sum())))
    chosen = sorted(candidates,key=lambda r:(-r['changes'],r['y0'],r['x0']))[:budget]
    with ink.publish(output) as out:
        ink.table(out/'changes.csv',chosen,
                  ['y0','x0','y1','x1','changes','added','removed','eligible'])
        ink.write_json(out/'summary.json',dict(threshold=threshold, budget=budget, side=side,
            changed_windows=len(candidates), selected=len(chosen),
            selected_changes=sum(r['changes'] for r in chosen),
            total_changes=sum(r['changes'] for r in candidates)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for fn, paths in [(intervals,('config','output')), (classify,('cache','output')),
                      (migration,('previous','candidate','output'))]:
        cmd = commands.add_parser(fn.__name__,help=fn.__doc__)
        cmd.set_defaults(fn=fn)
        for key in paths:
            cmd.add_argument(key,type=Path)
        if fn != intervals:
            cmd.add_argument('--threshold',type=float,default=.5)
        if fn != migration:
            cmd.add_argument('--rows',type=int,default=128)
        else:
            cmd.add_argument('--support',type=Path)
            cmd.add_argument('--side',type=int,default=128)
            cmd.add_argument('--budget',type=int,default=8)
    args = vars(parser.parse_args())
    args.pop('fn')(**args)
