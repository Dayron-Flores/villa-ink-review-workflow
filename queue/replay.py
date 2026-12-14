"""Select all windows before reading any target ink labels."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import tifffile as tif

import risk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1,str(ROOT))
from inference import ink

SOURCE = 'PHerc0009B'
CASES = ('PHerc0500P2','PHerc0841','PHerc0500P2-A','PHerc0500P2-B','PHerc0500P2-C',
         'PHerc0841-A','PHerc0841-B')
PLAN = '4854baec818706a1ec2d7cb1bd45815d2285ef2ba32dbe5f74064988cede05a3'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maps(path):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'blend'
        ink.fuse(path/'recipe.json',out,128)
        n = tif.imread(out/'sources.tif')
        if not (n == 3).all():
            raise ValueError('Three predictions required at every position')
        return tif.imread(out/'probability.tif'),tif.imread(out/'disagreement.tif')


def locations(args,case):
    if case in CASES[:2] or case == SOURCE:
        score = args.original/'training/scores'/(case+'-native_state.npy')
        tiles = args.source if case==SOURCE else args.original/'inference/tiles'
        return args.inputs/case, score, tiles/case
    return args.extra/'inputs'/case,args.extra/'scores'/(case+'.npy'),args.extra/'tiles'/case


def rank_all(args):
    if digest(Path(__file__).with_name('PLAN.md')) != PLAN:
        raise ValueError('Plan changed')
    ref,score,tiles = locations(args,SOURCE)
    depth,_ = maps(tiles)
    model = risk.fit(risk.load(score),risk.load(ref/'inklabels.npy'),
                     risk.load(ref/'supervision.npy'),risk.load(ref/'validation.npy'),depth)
    results = dict(plan_sha256=PLAN,source=SOURCE,n=model['n'],errors=model['errors'],
                   source_score_sha256=digest(score),cases={})
    for case in CASES:
        folder,path,tiles = locations(args,case)
        byte = risk.load(path)
        p = byte.astype('f4')/255
        valid = risk.binary(risk.load(folder/'supervision.npy'),p.shape)
        if p.shape != (1024,1024):
            raise ValueError('Expected a 1024 x 1024 crop')
        mean,spread = maps(tiles)
        scores = dict(depth=spread,margin=.5-np.abs(p-.5),risk=risk.estimate(model,byte),
                      joint=risk.estimate(model,byte,mean))
        proposals = {'coverage':risk.select(valid).tolist()}
        for name,value in scores.items():
            proposals[name] = risk.select(value).tolist()
            proposals[name+'_supported'] = risk.select(valid*value).tolist()
        results['cases'][case] = dict(raw_sha256=digest(path),
                                      mask_sha256=digest(folder/'supervision.npy'),indices=proposals)
    risk.save(args.output,results)


def measure_all(args):
    selection = json.loads(args.selection.read_text())
    assert selection['plan_sha256'] == PLAN and tuple(selection['cases']) == CASES
    result = dict(selection_sha256=digest(args.selection),cases={})
    for case,choices in selection['cases'].items():
        folder,path,_ = locations(args,case)
        assert choices['raw_sha256']==digest(path)
        assert choices['mask_sha256']==digest(folder/'supervision.npy')
        byte = risk.load(path)
        mask = risk.binary(risk.load(folder/'supervision.npy'),byte.shape)
        labels = risk.binary(risk.load(folder/'inklabels.npy'),byte.shape)
        err = risk.windows(((byte>=128) != labels) & mask).sum(axis=1)
        support = risk.windows(mask).sum(axis=1)
        outcomes = dict(random=dict(errors=float(err.sum()/8),support=float(support.sum()/8)))
        for method,idx in choices['indices'].items():
            assert len(idx)==len(set(idx))==8 and min(idx)>=0 and max(idx)<64
            outcomes[method] = dict(errors=int(err[idx].sum()),support=int(support[idx].sum()))
        result['cases'][case] = dict(total_errors=int(err.sum()),total_support=int(support.sum()),
                               labels_sha256=digest(folder/'inklabels.npy'),outcomes=outcomes)
    from verify import summarize
    result['summary'] = summarize(result['cases'])
    risk.save(args.output,result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    for cmd,fn,last in [('select',rank_all,'source'),('measure',measure_all,'selection')]:
        sub = commands.add_parser(cmd)
        sub.set_defaults(fn=fn)
        for key in ('inputs','original','extra',last,'output'):
            sub.add_argument(key,type=Path)
    args = p.parse_args()
    args.fn(args)
