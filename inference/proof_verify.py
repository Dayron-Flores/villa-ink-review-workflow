"""Recompute the aggregate table and cross-check the seven-crop record offline."""
import argparse
from pathlib import Path
import math
import json

CASES = ('PHerc0500P2','PHerc0841','PHerc0500P2-A','PHerc0500P2-B','PHerc0500P2-C',
         'PHerc0841-A','PHerc0841-B')
CUTS = (.4,.45,.5,.55,.6)
QUEUES = ('coverage','spread','spread_supported','margin','margin_supported',
          'native_margin','native_margin_supported','change','change_supported',
          'delta','delta_supported','risk','risk_supported')
BANDS = (32,65,128,256)
SIZE = 1024**2
HERE = Path(__file__).resolve().parent


def mean(values):
    return math.fsum(values)/len(values)


def summarize(key,cases):
    rows = [cases[k] for k in CASES]

    def sums(*fields):
        return {name:sum(row[name] for row in rows) for name in fields}

    if key=='I01':
        return dict(**sums('pixels','decode_errors'),byte_mae=mean([r['byte_mae'] for r in rows]),
                    unorm_mae=mean([r['unorm_mae'] for r in rows]),worst=max(r['worst_error'] for r in rows))
    if key=='I02':
        return dict(**sums('float_errors'),cutoffs=[dict(t=t,**{
            k:sum(r['cutoffs'][i][k] for r in rows) for k in ('early','late','stored')})
            for i,t in enumerate(CUTS)])
    if key=='I03':
        return sums('available_without_quorum','qualified','rejected','count_errors',
                    'invalid_scores','qualified_errors','untouched','untouched_errors','overlap_changed')
    if key=='I04':
        other = rows[1:]
        means = {k:mean([r[k] for r in other]) for k in ('selected','center','equal','depth3','native')}
        return dict(transfer_macro_brier=means,
                    calls_all=sum(r['calls_all'] for r in other), calls_plan=sum(r['calls_plan'] for r in other),
                    better_than_center=sum(r['selected'] < r['center'] for r in other),
                    better_than_equal=sum(r['selected'] < r['equal'] for r in other))
    if key=='I05':
        return {name:{k:mean([r[name][k] for r in rows]) for k in
                ('all_mean','all_p95','hard_cut','brier')} for name in ('hard','flat','gaussian','linear')}
    if key=='I06':
        return dict(queries=5*len(rows),pixels_per_query=SIZE,by_cutoff=[
            dict(t=t,**{k:sum(r[i][k] for r in rows) for k in rows[0][i] if k!='t'})
            for i,t in enumerate(CUTS)])
    if key=='I07':
        return {k:sum(s[k] for r in rows for s in r) for k in ('cells','empty','naive_errors','export_errors')}
    if key=='I08':
        def selection(group):
            table = {name:{k:sum(r[name][k] for r in group) for k in rows[0][name]}
                     for name in ('total',*QUEUES)}
            table['uniform_expected'] = {k:v/8 for k,v in table['total'].items()}
            return table
        return dict(all=selection(rows),transfer=selection(rows[1:]),additional=selection(rows[2:]))
    if key=='I09':
        return [dict(rows=n,**{k:sum(r[i][k] for r in rows) for k in rows[0][i] if k!='rows'})
                for i,n in enumerate(BANDS)]
    if key=='I10':
        return sums('n','foreground','objects','before_wrong_alpha','after_wrong_alpha',
                    'per_object_errors','svg_bytes')
    raise ValueError('Unknown proof key')


def verify_case(item,case,rerun,queues):
    a,b,c,d,e,f,g,h,i,j = (item[f'I{k:02}'] for k in range(1,11))
    assert a['pixels']==SIZE and a['decode_errors']==0
    assert 0 < a['unorm_mae'] < a['byte_mae'] < .002 and a['worst_error']<8e-6
    assert b['float_errors']==0 and [r['t'] for r in b['cutoffs']]==list(CUTS)
    assert all(0<=r['early']<=SIZE and 0<=r['late']<=SIZE and r['stored']==0 for r in b['cutoffs'])
    assert c['qualified']+c['rejected']==c['available_without_quorum']==SIZE
    assert c['rejected']==256**2 and c['untouched']==SIZE-384**2
    assert 0<=c['overlap_changed']<=384**2-256**2
    assert c['qualified_errors']==0
    assert c['count_errors']==c['invalid_scores']==c['untouched_errors']==0
    assert d['calls_plan']==9 and d['calls_all']==27 and d['start']==5
    assert all(0<d[n]<1 for n in ('native','equal','selected','center','depth3'))
    assert d['max_error']<1e-7 and e['max_error']<1e-7
    assert e['linear']['brier']==d['equal']
    if case in rerun:
        observed = rerun[case]
        assert observed['new_forwards']==observed['exact_matches']==d['calls_plan']
        assert observed['original_tiles']==d['calls_all'] and observed['start']==d['start']
        assert observed['selected_brier']==d['selected']
        assert len(observed['concatenated_sha256'])==64
    for k in ('linear','flat','hard','gaussian'):
        assert all(0<=v<=1 for v in e[k].values())
    assert [s['t'] for s in f]==list(CUTS)
    for q in f:
        assert q['splits']+q['always_ink']+q['always_clear']==SIZE
        assert 0<=q['missed_by_margin']<=q['splits'] and q['state_errors']==0
    assert [r['level'] for r in g]==[1,2,3,4,5]
    for r in g:
        unit = 2**r['level']
        assert r['cells']==math.ceil(1021/unit)*math.ceil(1019/unit)
        assert 0<=r['empty']<=r['cells'] and 0<=r['naive_errors']<=r['cells'] and r['export_errors']==0
    assert len(h['orders_sha256'])==64
    assert h['total']['support']==d['labeled']
    for name in queues:
        u = h[name]
        assert 0<=u['windows']<=8 and 0<=u['support']<=u['windows']*128**2
        assert u['rescues']<=u['errors']<=u['support']
        assert u['regressions']+u['rescues']<=min(u['changes'],u['support'])
        assert all(0<=u[k]<=h['total'][k] for k in h['total'])
        assert u['support']<=h['coverage']['support']
        assert u['changes']<=h['change']['changes']
        assert u['regressions']+u['rescues']<=h['change_supported']['regressions']+h['change_supported']['rescues']
    assert [r['rows'] for r in i]==list(BANDS)
    for r in i:
        assert r['before_fragments']>=r['after_components']==j['objects']
        assert r['after_id_errors']==r['after_filtered_pixel_errors']==0
    assert j['n']==SIZE and 0<=j['before_wrong_alpha']<=SIZE
    assert j['after_wrong_alpha']==j['per_object_errors']==0
    assert f[2]['always_ink']<=j['foreground']<=f[2]['always_ink']+f[2]['splits']


def verify_external(report):
    assert report['case']=='PHerc0814'
    assert set(report['checks'])=={f'I{k:02}' for k in range(1,11)}
    verify_case(report['checks'],report['case'],{},[k for k in QUEUES if not k.startswith('risk')])
    assert len(report['raw_sha256'])==len(report['support_sha256'])==len(report['ink_sha256'])==64
    print(report['case'],'external controls validated')


def verify(report):
    """Check independent identities and compare original controls with the new measurements."""
    descriptions = json.loads((HERE/'methods.json').read_text())
    first = json.loads((HERE/'production.json').read_text())
    evidence = json.loads((HERE/'evidence.json').read_text())
    assert set(report)=={f'I{k:02}' for k in range(1,11)}
    for key,entry in report.items():
        assert all(entry[k]==v for k,v in descriptions[key].items())
        assert set(entry['cases'])==set(CASES)
        assert summarize(key,entry['cases'])==entry['measurement']
    with (HERE/'depth_recheck.json').open() as f:
        rerun = json.load(f)
    assert set(rerun)==set(CASES[1:])
    for case in CASES:
        item = {key:v['cases'][case] for key,v in report.items()}
        verify_case(item,case,rerun,QUEUES)
        b,d,h,i,j = (item[key] for key in ('I02','I04','I08','I09','I10'))
        if case in first:
            legacy = first[case]
            assert legacy['I09']==i and legacy['I10']==j
            assert legacy['I04']['source_selected_depth']==d['start']
            assert abs(legacy['I04']['source_selected_brier']-d['selected'])<1e-7
            assert evidence[case]['I02']['before_class_changes']==b['cutoffs'][2]['early']
            assert h['spread']['errors']==legacy['I08'][1]['depth_spread']['errors']
            assert h['margin']['errors']==legacy['I08'][1]['low_margin']['errors']
        print(case,'validated')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',nargs='?',type=Path,default=HERE/'proof.json')
    p.add_argument('--external',type=Path)
    args = p.parse_args()
    verify(json.loads(args.report.read_bytes()))
    if args.external:
        verify_external(json.loads(args.external.read_bytes()))
