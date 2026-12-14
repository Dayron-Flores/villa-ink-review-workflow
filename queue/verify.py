"""Recompute every aggregate and check comparable controls using standard Python."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(cases):
    groups = {'all':list(cases),'original':[c for c in cases if '-' not in c],
              'extra':[c for c in cases if '-' in c]}
    for scroll in ('PHerc0500P2','PHerc0841'):
        groups[scroll] = [c for c in cases if c.startswith(scroll)]
    totals = {}
    for group,names in groups.items():
        tables = [cases[c]['outcomes'] for c in names]
        total = sum(cases[c]['total_errors'] for c in names)
        by_method = {}
        for method in tables[0]:
            reference = 'margin_supported' if method.endswith('_supported') or method=='coverage' else 'margin'
            errors = sum(t[method]['errors'] for t in tables)
            support = sum(t[method]['support'] for t in tables)
            changes = [t[method]['errors']-t[reference]['errors'] for t in tables]
            by_method[method] = dict(errors=errors,support=support,rate=errors/max(1,support),
                share_of_errors=errors/total,vs_margin=sum(changes),wins=sum(d>0 for d in changes),
                ties=changes.count(0),losses=sum(d<0 for d in changes))
        totals[group] = by_method
    return totals


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    selected = json.loads((root/'selection.json').read_text())
    out = json.loads((root/'results.json').read_text())
    home = Path(__file__).resolve().parent
    assert selected['plan_sha256'] == sha(home/'PLAN.md')
    assert selected['source']=='PHerc0009B' and selected['n']==838677
    assert out['selection_sha256']==sha(root/'selection.json')
    assert selected['cases'].keys() == out['cases'].keys()
    assert len(out['cases'])==7 and 'PHerc0009B' not in out['cases']
    assert summarize(out['cases']) == out['summary']
    base = json.loads((home.parent/'review.json').read_text())
    extra = json.loads((home.parent/'replication.json').read_text())['cases']
    for case,data in out['cases'].items():
        rows = data['outcomes']
        idx = selected['cases'][case]['indices']
        assert len(rows)==10 and set(rows)==set(idx)|{'random'}
        for name,values in rows.items():
            assert 0<=values['errors']<=values['support']<=8*128**2
            assert values['support'] <= rows['coverage']['support']
            if name != 'random':
                assert len(idx[name])==len(set(idx[name]))==8
                assert 0<=min(idx[name])<=max(idx[name])<64
        assert rows['random']['errors']*8==data['total_errors']
        assert rows['random']['support']*8==data['total_support']
        if case in base:
            assert rows['depth']['errors']==base[case]['depth']['selected_errors']
            assert rows['depth']['support']==base[case]['depth']['selected_supervised']
            assert data['total_errors']==base[case]['depth']['total_errors']
        else:
            for name,prior in extra[case]['review']['8'].items():
                assert rows[name]==prior, (case,name,rows[name],prior)
    print('Seven crops, nine queues and uniform expectation checked against earlier controls.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    check(p.parse_args().folder)
