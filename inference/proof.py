"""Reproduce the fixed seven-crop reliability study on previously generated predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile as tif

import ink
import production_replay
import sensitivity
from proof_verify import CASES, CUTS, summarize, verify


def count(a):
    return int(np.count_nonzero(a))


def paths(inputs,original,extra,case):
    if '-' in case:
        return extra/'inputs'/case,extra/'tiles'/case,extra/'scores'/(case+'.npy')
    return inputs/case,original/'inference/tiles'/case,original/'training/scores'/(case+'-native_state.npy')


def load_json(path):
    return json.loads(path.read_bytes())


def recipe_at(folder):
    spec = load_json(folder/'recipe.json')
    assert spec['shape']==[1024,1024] and spec['feather']==64 and spec['quorum']==2
    assert [s['name'] for s in spec['sources']]==['depth_3','depth_4','depth_5']
    for start,entry in enumerate(spec['sources'],3):
        assert len(entry['tiles'])==9 and entry['scale']==1
        for tile,(y,x) in zip(entry['tiles'],np.ndindex(3,3)):
            assert tile['offset']==[320*y,320*x] and tile['path']==f'{start}-{320*y}-{320*x}.npy'
            tile['path'] = str((folder/tile['path']).resolve())
    return spec


def fuse_spec(d,name,spec):
    config = d/(name+'.json')
    ink.write_json(config,spec)
    ink.fuse(config,d/name,rows=83)
    return tif.imread(d/name/'probability.tif')


def block_counts(a):
    return a.reshape(8,128,8,128).sum(axis=(1,3)).ravel()


def order(a):
    return np.argsort(-block_counts(a.astype('f8')),kind='stable')[:8].tolist()


def selected_csv(path):
    with path.open() as f:
        return [int(r['y0'])//128*8+int(r['x0'])//128 for r in csv.DictReader(f)]


def prepare(d,folder,score,support,*,archived=True):
    """Build all proposals before any target ink raster is consulted."""
    d.mkdir()
    ink.fuse(folder/'recipe.json',d/'mean',rows=128)
    old = d/'mean/probability.tif'
    spread = d/'mean/disagreement.tif'
    p = tif.imread(old)
    spec = recipe_at(folder)
    spec['sources'] = spec['sources'][2:]
    spec['quorum'] = 1
    # In this replay no tile from either other depth enters the candidate.
    new = fuse_spec(d,'candidate',spec)
    reduced = d/'candidate/probability.tif'
    mask = ink.binary(ink.read(support),p.shape)
    b = ink.read(score)
    assert b.dtype == np.uint8 and b.shape == p.shape
    changed = (p>=.5)!=(new>=.5)
    sources = {'spread':tif.imread(spread),
               'delta':np.abs(p.astype('f8')-new),
               'margin':.5-np.abs(p.astype('f8')-.5),
               'native_margin':.5-np.abs(b.astype('f8')/255-.5)}
    queues = {'coverage':order(mask)}
    for name,value in sources.items():
        queues[name] = order(value)
        queues[name+'_supported'] = order(value*mask)
    ink.queue(spread,d/'blind',side=128,limit=8)
    assert selected_csv(d/'blind/review.csv')==queues['spread']
    for name,arg in (('change',None),('change_supported',support)):
        sensitivity.migration(old,reduced,d/name,support=arg)
        counted = changed if arg is None else changed&mask
        indices = selected_csv(d/name/'changes.csv')
        counts = block_counts(counted)
        assert indices == [i for i in order(counted) if counts[i]>0]
        assert load_json(d/name/'summary.json')['selected_changes']==int(counts[indices].sum())
        queues[name] = indices
    # Additional comparator from the previously frozen score-only review experiment.
    if archived:
        previous = load_json(Path(__file__).resolve().parents[1]/'queue/selection.json')['cases'][folder.name]
        assert previous['raw_sha256']==hashlib.sha256(score.read_bytes()).hexdigest()
        assert previous['mask_sha256']==hashlib.sha256(support.read_bytes()).hexdigest()
        for key in ('risk','risk_supported'):
            queues[key] = previous['indices'][key]
    ink.write_json(d/'orders.json',queues)
    sensitivity.intervals(folder/'recipe.json',d/'cache',rows=101)
    return hashlib.sha256((d/'orders.json').read_bytes()).hexdigest()


def independent_blends(folder):
    """Direct full-frame controls. No model or annotation calls."""
    kernel = np.exp(-.5*((np.arange(384)-191.5)/64)**2)
    gaussian = np.outer(kernel,kernel)
    stacks = {name:np.zeros((3,1024,1024)) for name in ('flat','linear','gaussian','hard')}
    masses = {name:np.zeros((1024,1024)) for name in stacks}
    for y in (0,320,640):
        for x in (0,320,640):
            def axis(k,hard):
                a = np.ones(384)
                ramp = np.r_[np.zeros(32),np.ones(32)] if hard else np.arange(1,65)/65
                if k: a[:64] = ramp
                if k!=640: a[-64:] = ramp[::-1]
                return a
            weights = dict(flat=1,gaussian=gaussian,hard=np.outer(axis(y,True),axis(x,True)),
                           linear=np.outer(axis(y,False),axis(x,False)))
            dst = np.s_[y:y+384,x:x+384]
            for i,z in enumerate([3,4,5]):
                tile = np.load(folder/f'{z}-{y}-{x}.npy',allow_pickle=False)
                for name,weight in weights.items():
                    stacks[name][i][dst] += weight*tile
                    if i==0:
                        masses[name][dst] += weight
    for name in stacks:
        stacks[name] /= masses[name]
    return stacks


def archive(d,planes):
    source = planes[1]
    encoded = np.rint(source*65535).astype('u2')
    tif.imwrite(d/'archive.tif',encoded,compression='deflate')
    spec = dict(shape=list(source.shape),sources=[
        dict(name='depth_4',scale=65535,tiles=[dict(path='archive.tif')])])
    restored = fuse_spec(d,'restored',spec)
    exact = (encoded.astype('f8')/65535).astype('f4')
    np.testing.assert_array_equal(restored,exact)
    return dict(pixels=int(source.size),byte_mae=float(np.abs(np.rint(source*255)/255-source).mean()),
                unorm_mae=float(np.abs(restored-source).mean()),
                worst_error=float(np.abs(restored-source).max()),decode_errors=count(restored!=exact))


def precision(d,planes):
    stack = planes.astype('f4')
    reference = stack.mean(axis=0,dtype='f8').astype('f4')
    specs = []
    for i,plane in enumerate(stack):
        name = f'member{i}.npy'
        np.save(d/name,plane,allow_pickle=False)
        specs.append(dict(name=str(i),scale=1,tiles=[dict(path=name)]))
    actual = fuse_spec(d,'direct',dict(shape=list(reference.shape),sources=specs))
    np.testing.assert_array_equal(actual,reference)
    # Independent arithmetic equivalent of Villa soft mean for three normalized maps.
    early = ((np.rint(stack*255).astype('u4').sum(axis=0)+1)//3)/255
    late = np.rint(reference.astype('f8')*255)/255
    return dict(float_errors=count(actual!=reference),cutoffs=[
        dict(t=t,early=count((early>=t)!=(reference>=t)),late=count((late>=t)!=(reference>=t)),
             stored=count((actual>=t)!=(reference>=t))) for t in CUTS])


def interruption(d,folder,p):
    spec = recipe_at(folder)
    for entry in spec['sources'][:2]:
        entry['tiles'].pop(4)
    retained = fuse_spec(d,'partial',spec)
    counts = tif.imread(d/'partial/sources.tif')
    keep = np.ones_like(p,bool)
    keep[384:640,384:640] = False
    expected = np.where(keep,3,1)
    assert np.array_equal(counts,expected)
    assert np.array_equal(np.isfinite(retained),keep)
    # Missing tiles alter overlap values. Compare only the genuinely unaffected area.
    unaffected = keep.copy()
    unaffected[320:704,320:704] = False
    assert np.array_equal(p[unaffected],retained[unaffected])
    # Independently recompute the expected active weighted mean after the loss.
    available = []
    for src in spec['sources']:
        a,b = np.zeros((2,*p.shape),dtype='f8')
        for tile in src['tiles']:
            y,x = tile['offset']
            def basis(k):
                w = np.ones(384)
                if k: w[:64] = np.arange(1,65)/64
                if k<640: w[-64:] = np.arange(64,0,-1)/64
                return w
            w = np.outer(basis(y),basis(x))
            a[y:y+384,x:x+384] += w*np.load(tile['path'],allow_pickle=False)
            b[y:y+384,x:x+384] += w
        available.append(a[keep]/b[keep])
    rebuilt = np.mean(available,axis=0).astype('f4')
    assert np.array_equal(rebuilt,retained[keep])
    return dict(qualified_errors=count(rebuilt!=retained[keep]),
                available_without_quorum=count(counts>0),qualified=count(keep),rejected=count(~keep),
                count_errors=count(counts!=expected),invalid_scores=count(np.isfinite(retained)&~keep),
                untouched=count(unaffected),untouched_errors=count(p[unaffected]!=retained[unaffected]),
                overlap_changed=count(keep&(p!=retained)))


def brier(p,y,use):
    return float(np.mean((p[use].astype('f8')-y[use])**2))


def plan(d,y,use,p,planes,score):
    new = tif.imread(d/'candidate/probability.tif')
    err = np.abs(new-planes[2])
    assert err.max() < 1e-7
    tiles = load_json(d/'candidate.json')['sources'][0]['tiles']
    assert len(tiles)==9 and all(Path(t['path']).name.startswith('5-') for t in tiles)
    return dict(labeled=count(use),calls_all=27,calls_plan=len(tiles),start=5,
                selected=brier(new,y,use),equal=brier(p,y,use),native=brier(score.astype('f8')/255,y,use),
                depth3=brier(planes[0],y,use),center=brier(planes[1],y,use),
                max_error=float(err.max()))


def continuity(stacks,p,y,use):
    def stats(a):
        v = a.astype('f8')
        jumps = []
        for b in (v,v.T):
            edges = [320,352,384,640,672,704]
            jumps.append(np.abs(b[edges]-b[np.subtract(edges,1)]))
        jumps = np.concatenate(jumps,axis=1)
        return dict(all_mean=float(jumps.mean()),all_p95=float(np.quantile(jumps,.95)),
                    hard_cut=float(jumps[[1,4]].mean()),brier=brier(a,y,use))
    err = np.abs(stacks['linear'].mean(axis=0)-p)
    assert err.max() < 1e-7
    result = {k:stats(a.mean(axis=0)) for k,a in stacks.items() if k!='linear'}
    return dict(**result,linear=stats(p),max_error=float(err.max()))


def sensitivity_checks(d,p,y,use,planes):
    results = []
    lo,hi = (tif.imread(d/'cache'/s) for s in ('lower.tif','upper.tif'))
    stack = planes.astype('f4')
    np.testing.assert_allclose(lo,stack.min(axis=0),atol=1e-7,rtol=0)
    np.testing.assert_allclose(hi,stack.max(axis=0),atol=1e-7,rtol=0)
    for i,t in enumerate(CUTS):
        out = d/f'flags{i}'
        sensitivity.classify(d/'cache',out,threshold=t,rows=137)
        state = tif.imread(out/'state.tif')
        vote = stack.astype('f8')>=t
        expected = np.where(vote.all(axis=0),255,np.where(vote.any(axis=0),127,0))
        assert np.array_equal(expected,state)
        split = state==127
        n = count(split)
        distance = np.abs(p.astype('f8')-t)
        low = np.zeros_like(split)
        if n:
            low.ravel()[np.argsort(distance.ravel(),kind='stable')[:n]] = True
        data = dict(t=t,splits=n,always_ink=count(state==255),always_clear=count(state==0),
                    missed_by_margin=count(split&~low),state_errors=count(state!=expected))
        if t==.5:
            error = (y!=(p>=.5))&use
            data.update(split_label_errors=count(split&error),margin_label_errors=count(low&error))
        results.append(data)
    return results


def pyramid(d,p,use):
    base = p[:1021,:1019].astype('f8')
    base[~use[:1021,:1019]] = np.nan
    np.save(d/'footprint.npy',base.astype('f4'))
    ink.pyramid(d/'footprint.npy',d/'reduced',levels=5)

    def direct(a,s):
        padded = np.pad(a,((0,-a.shape[0]%s),(0,-a.shape[1]%s)),constant_values=np.nan)
        blocks = padded.reshape(padded.shape[0]//s,s,padded.shape[1]//s,s)
        counts = np.isfinite(blocks).sum(axis=(1,3))
        return np.divide(np.nansum(blocks,axis=(1,3)),counts,where=counts>0,
                         out=np.full(counts.shape,np.nan))
    naive = base
    report = []
    with tif.TiffFile(d/'reduced/pyramid.tif') as f:
        for i in range(1,6):
            correct = direct(base,2**i)
            naive = direct(naive,2)
            observed = f.series[0].levels[i].asarray()
            def misses(a):
                return count(~np.isclose(a,correct,rtol=0,atol=1e-7,equal_nan=True))
            assert misses(observed)==0
            report.append(dict(level=i,cells=int(correct.size),empty=count(np.isnan(correct)),
                               naive_errors=misses(naive),export_errors=misses(observed)))
    return report


def migration_checks(d,p,y,use,signature):
    old = p>=.5
    new = tif.imread(d/'candidate/probability.tif')>=.5
    changed = new!=old
    old_err = (y!=old)&use
    transitions = dict(support=use,changes=changed,errors=old_err,
                       regressions=changed&use&~old_err,rescues=changed&old_err)
    blocks = {k:block_counts(a) for k,a in transitions.items()}
    queues = load_json(d/'orders.json')
    assert signature==hashlib.sha256((d/'orders.json').read_bytes()).hexdigest()
    stats = {'total':{k:int(a.sum()) for k,a in blocks.items()}}
    for name,ids in queues.items():
        stats[name] = dict(windows=len(ids),**{k:int(a[ids].sum()) for k,a in blocks.items()})
    return dict(orders_sha256=signature,**stats)


def measure(d,target,folder,score,signature):
    f = d/'mean/probability.tif'
    p = tif.imread(f)
    use = ink.binary(ink.read(target/'supervision.npy'),p.shape)
    y = ink.binary(ink.read(target/'inklabels.npy'),p.shape)
    stacks = independent_blends(folder)
    planes = stacks['linear']
    rows = [archive(d,planes),precision(d,planes),interruption(d,folder,p),
            plan(d,y,use,p,planes,ink.read(score)),continuity(stacks,p,y,use),
            sensitivity_checks(d,p,y,use,planes),pyramid(d,p,use),
            migration_checks(d,p,y,use,signature),
            production_replay.region_checks(d,f,p>=.5),
            production_replay.vector_checks(d,p>=.5)]
    return rows


def run(inputs,original,extra,work):
    work.mkdir(parents=True,exist_ok=False)
    metadata = load_json(Path(__file__).with_name('methods.json'))
    results = {k:dict(**v,cases={}) for k,v in metadata.items()}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        signatures = {}
        for case in CASES:
            target,folder,score = paths(inputs,original,extra,case)
            signatures[case] = prepare(Path(tmp)/case,folder,score,target/'supervision.npy')
        print('All seven window selections frozen',flush=True)
        for case in CASES:
            target,folder,score = paths(inputs,original,extra,case)
            d = Path(tmp)/case
            rows = measure(d,target,folder,score,signatures[case])
            for i,value in enumerate(rows,1):
                results[f'I{i:02}']['cases'][case] = value
            print(case,'ten controls complete',flush=True)
    for key,entry in results.items():
        entry['measurement'] = summarize(key,entry['cases'])
    verify(results)
    ink.write_json(work/'proof.json',results)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','original','extra','work'):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
