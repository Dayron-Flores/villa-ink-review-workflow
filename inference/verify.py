"""Audit the recorded aggregates offline using the Python standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def check_scores(record, positives):
    total = record['tp'] + record['fn']
    assert total == positives
    assert 0 <= record['fp'] <= record['n'] - total
    assert math.isclose(record['f1'], 2*record['tp'] /
                        (total + record['tp'] + record['fp']), abs_tol=1e-12)


def check(record):
    assert record['device'] == 'cpu'
    assert record['base'] == 'f182f60bde294c50583515b7a1e97e44386af848'
    assert math.isclose(sum(record['weights']['weights'].values()), 1)
    assert record['weights']['supervised'] == 791774
    for case, role, n, positives in [('PHerc0500P2','calibration',791774,140034),
                                      ('PHerc0841','transfer',801675,179810)]:
        data = record[case]
        assert role == data['role']
        assert len(data['tile_sha256']) == 27 and len(data['input_sha256']) == 3
        assert data['I01']['n'] == data['I02']['n'] == 1024**2
        for key in ('after_wrong_u8','after_wrong_float32'):
            assert data['I01'][key] == 0
        for key in ('after_class_changes','after_float32_errors'):
            assert data['I02'][key] == 0
        for key in ('after_quorum_violations','after_count_errors','after_value_errors'):
            assert data['I03'][key] == 0
        for key in ('I04','I05','I06'):
            assert 0 <= data[key]['reference_max_error'] <= 1e-7
        assert data['I05']['after_brier'] == data['I04']['before_brier']
        d = data['I06']
        assert d['split_errors'] == 0
        assert d['supervised_conflicts'] + d['supervised_unanimous'] == n
        assert d['after_defined'] == 1024**2
        assert len(data['I07']) == 6
        for lv, sub in enumerate(data['I07']):
            assert sub['level'] == lv and sub['after_errors'] == 0
            assert sub['shape'] == [math.ceil(x/(2**lv)) for x in [1021,1019]]
            assert sub['max_error'] <= 1e-7
        q = data['I08']
        assert q['identical_to_independent_top8']
        for field in ('before_row_major','after_ranked'):
            row = q[field]
            assert row['pixels'] == 8*128**2
            assert row['error_fraction'] == row['errors']/row['supervised']
        baseline = data['I09']['before']
        assert baseline['n'] == n and baseline == data['I10']['before_threshold']
        errors = baseline['fp'] + baseline['fn']
        assert errors == d['labeled_errors_on_conflicts'] + d['labeled_errors_on_unanimous']
        assert q['uniform_expected_errors'] == errors/8 and q['uniform_expected_support'] == n/8
        assert record['cutoff']['threshold'] == data['I09']['threshold']
        assert data['I10']['mask_mismatches'] == data['I10']['box_errors'] == 0
        for item in (baseline, data['I09']['after'], data['I10']['after_hysteresis']):
            check_scores(item, positives)
        print(case, 'I01-I10 consistent')


def check_production(records, extra):
    """Cross-check the additional controls and production outputs."""
    assert set(extra) == {'PHerc0500P2','PHerc0841'}
    loss = extra['PHerc0500P2']['I04']['single_depth_brier']
    winner = min(range(3),key=loss.__getitem__)
    for case, d in extra.items():
        base = records[case]
        assert len(d['probability_sha256']) == 64
        assert 0 < d['I01']['after_uint16_mae'] < d['I01']['before_byte_mae']
        assert d['I01']['worst_uint16'] < 8e-6
        assert [x['threshold'] for x in d['I02']] == [.4,.45,.5,.55,.6]
        assert d['I02'][2]['before'] == base['I02']['before_class_changes']
        assert all(x['after']==0 for x in d['I02'])
        q = d['I03']
        assert q['files_missing']==2 and q['after_unqualified']==0
        assert q['before_unqualified']==256**2 and q['valid_retained']==1024**2-256**2
        choice = d['I04']
        assert choice['source_selected_depth']==winner+3
        assert choice['source_selected_brier']==choice['single_depth_brier'][winner]
        if case=='PHerc0841':
            assert choice['forwards_before']==27
            assert choice['forwards_after']==choice['byte_identical_tiles']==9
            assert abs(choice['direct_brier']-choice['source_selected_brier']) < 1e-8
        assert d['I05']['feather_jump'] < d['I05']['hard_jump']
        assert d['I05']['feather_brier']==base['I05']['after_brier']
        pixel = d['I06']
        assert pixel['depth_split']['n']==pixel['low_margin']['n']==base['I06']['conflicting_depth_classes']
        assert pixel['depth_split']['errors']==base['I06']['labeled_errors_on_conflicts']
        for field in ('n','labeled','errors'):
            assert (pixel['depth_split'][field]-pixel['extra_conflicts'][field] ==
                    pixel['low_margin'][field]-pixel['low_margin_only'][field])
        assert [r['level'] for r in d['I07']] == [1,2,3,4,5]
        assert all(r['after']==0 for r in d['I07'])
        assert sum(r['before'] for r in d['I07'])>0
        assert [r['budget'] for r in d['I08']]==[4,8,16]
        for r in d['I08']:
            assert r['depth_spread']['n']==r['low_margin']['n']==128**2*r['budget']
            assert r['uniform_expected_errors']==base['I08']['uniform_expected_errors']*r['budget']/8
        assert d['I08'][1]['depth_spread']['errors']==base['I08']['after_ranked']['errors']
        assert [r['rows'] for r in d['I09']]==[32,65,128,256]
        for r in d['I09']:
            assert r['before_fragments']>r['after_components']==d['I10']['objects']
            assert r['after_id_errors']==r['after_filtered_pixel_errors']==0
        assert d['I10']['before_wrong_alpha']>0
        assert d['I10']['after_wrong_alpha']==d['I10']['per_object_errors']==0
        print(case, 'production controls consistent')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', nargs='?', type=Path, default=Path(__file__).with_name('evidence.json'))
    parser.add_argument('--production',type=Path)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    records = json.loads(raw)
    check(records)
    extra = args.production or args.report.with_name('production.json')
    check_production(records, json.loads(extra.read_bytes()))
    print('SHA-256', hashlib.sha256(raw).hexdigest())
