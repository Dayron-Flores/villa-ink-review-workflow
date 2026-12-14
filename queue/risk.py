"""Fit error frequencies on a reference crop and queue equal-size review windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def save(path, values):
    with Path(path).open('x') as out:
        json.dump(values, out, indent=2, allow_nan=False)
        out.write('\n')


def load(path):
    if Path(path).suffix.lower() in ('.tif','.tiff'):
        import tifffile
        return tifffile.imread(path)
    return np.load(path,allow_pickle=False)


def byte_index(score):
    if score.dtype != np.uint8 or score.ndim != 2 or not score.size:
        raise ValueError('Expected a nonempty uint8 score plane')
    return score.astype(np.int32)//8


def plane_index(score, depth):
    if (depth.shape != score.shape or not np.isfinite(depth).all()
            or depth.min() < 0 or depth.max() > 1):
        raise ValueError('Depth mean must be registered and in [0,1]')
    return 16*byte_index(score) + np.minimum((16*depth.astype('f8')).astype('i4'),15)


def binary(a,shape):
    if a.shape != shape or not np.isin(a,[0,1,255]).all():
        raise ValueError('Expected a registered binary mask')
    return a > 0


def fit(score, labels, supervision, validation, depth=None):
    """Estimate P(native class differs from the annotation | native score [, depth])."""
    idx = byte_index(score)
    valid = binary(supervision,score.shape) & ~binary(validation,score.shape)
    if not valid.any():
        raise ValueError('No eligible source positions')
    y = binary(labels,score.shape)
    error = (score[valid] >= 128) != y[valid]

    def rates(index, size, prior):
        key = index[valid]
        counts = np.bincount(key,minlength=size)
        failures = np.bincount(key[error],minlength=size)
        return (failures + 64*prior)/(counts + 64)

    base = rates(idx,32,error.mean())
    model = dict(n=int(valid.sum()),errors=int(error.sum()),raw=base.tolist())
    if depth is not None:
        joint = rates(plane_index(score,depth),512,np.repeat(base,16))
        model['joint'] = joint.tolist()
    return model


def estimate(model,score,depth=None):
    if depth is None:
        key, index, size = 'raw', byte_index(score), 32
    else:
        key, index, size = 'joint', plane_index(score,depth), 512
    table = np.asarray(model.get(key,[]),dtype='f8')
    if table.shape != (size,) or not np.isfinite(table).all() or table.min()<0 or table.max()>1:
        raise ValueError(f'Invalid or missing {key} error table')
    return table[index]


def windows(field,side=128):
    h,w = field.shape
    if side < 1 or h%side or w%side:
        raise ValueError('Both dimensions must contain whole review squares')
    return field.reshape(h//side,side,w//side,side).transpose(0,2,1,3).reshape(-1,side**2)


def select(values, budget=8, side=128):
    scores = windows(values,side).mean(axis=1)
    if not np.isfinite(scores).all() or not 1<=budget<=scores.size:
        raise ValueError('Invalid review budget or scores')
    return np.argsort(-scores,kind='stable')[:budget]


def train(args):
    depth = load(args.depth) if args.depth else None
    model = fit(load(args.score),load(args.labels),load(args.support),load(args.validation),depth)
    save(args.output,model)


def queue(args):
    score = load(args.score)
    depth = load(args.depth) if args.depth else None
    values = estimate(json.loads(args.model.read_text()),score,depth)
    if args.support:
        values *= binary(load(args.support),score.shape)
    indices = select(values,args.budget,args.side)
    with args.output.open('x',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['rank','y0','x0','y1','x1','predicted_errors'])
        for rank,i in enumerate(indices,1):
            row,col = divmod(int(i),score.shape[1]//args.side)
            y,x = row*args.side,col*args.side
            expected = float(values[y:y+args.side,x:x+args.side].sum())
            writer.writerow([rank,y,x,y+args.side,x+args.side,expected])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name,fn,paths in [('fit',train,('score','labels','support','validation','output')),
                          ('rank',queue,('model','score','output'))]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(fn=fn)
        for key in paths:
            cmd.add_argument(key,type=Path)
        cmd.add_argument('--depth',type=Path,help='Optional probability.tif from three-depth fusion')
        if name == 'rank':
            cmd.add_argument('--support',type=Path)
            cmd.add_argument('--budget',type=int,default=8)
            cmd.add_argument('--side',type=int,default=128)
    args = parser.parse_args()
    args.fn(args)
