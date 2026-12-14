"""Reproduce the two-crop CPU benchmark using disposable working rasters."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import cv2
import numpy as np
import scipy
import sklearn
import tifffile as tif
import torch
from scipy import ndimage
from sklearn.metrics import precision_recall_curve
from vesuvius.ink_detection.preprocessing import merge_predictions as villa
from vesuvius.ink_detection.inference import infer

import ink
import predict


BASE = 'f182f60bde294c50583515b7a1e97e44386af848'
MERGE_SHA = 'c9e6213876216c9a7db07ec80c5ec47d6be7ef24a8f876e46c2da559323e1b42'
SHAPE = (1024, 1024)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count(mask):
    return int(np.count_nonzero(mask))


def measure(mask, truth, use):
    tp = count(mask & truth & use)
    fp = count(mask & ~truth & use)
    fn = count(~mask & truth & use)
    return dict(tp=tp, fp=fp, fn=fn, n=count(use), f1=2*tp / (2*tp+fp+fn))


def check(p, ref, tol=1e-7):
    np.testing.assert_allclose(p, ref, atol=tol, rtol=0, equal_nan=True)
    return float(np.nanmax(np.abs(p-ref)))


def mosaic_reference(folder, feather):
    """Independent separable crossfade specifically for the 64-px overlap."""
    result = np.zeros((3, *SHAPE), dtype='f8')
    mass = np.zeros_like(result)
    ramp = np.arange(1, 65) / 65

    def axis(k):
        a = np.ones(384)
        if k and feather:
            a[:64] = ramp
        if k < 640 and feather:
            a[-64:] = ramp[::-1]
        return a

    for i, z in enumerate([3, 4, 5]):
        for y in (0, 320, 640):
            for x in (0, 320, 640):
                tile = np.load(folder / f'{z}-{y}-{x}.npy', allow_pickle=False)
                weight = np.outer(axis(y), axis(x))
                result[i, y:y+384, x:x+384] += weight*tile
                mass[i, y:y+384, x:x+384] += weight
    return result / mass


def seam_jump(a):
    indices = [320, 384, 640, 704]
    return float(np.mean([np.abs(b[indices] - b[np.array(indices)-1]).mean()
                          for b in (a, a.T)]))


def brier(p, y, use):
    return float(np.mean((p[use].astype('f8') - y[use])**2))


def make_recipe(d, entries, quorum=1):
    path = d / 'local.json'
    ink.write_json(path, dict(shape=list(SHAPE), sources=entries, quorum=quorum))
    return path


def test_encoding(d, maps):
    # Re-encode real predictions as a common external uint16 probability TIFF.
    u = np.rint(maps[1] * 65535).astype('u2')
    tif.imwrite(d / 'encoded.tif', u)
    villa.merge_prediction_files([d / 'encoded.tif'], d / 'villa.tif', merge_method='soft_mean')
    before = tif.imread(d / 'villa.tif')
    assert np.array_equal(before, villa.merge_soft_mean_chunk([u]))
    recipe = make_recipe(d, [dict(name='reader', scale=65535, tiles=[dict(path='encoded.tif')])])
    ink.fuse(recipe, d / 'unorm', rows=79)
    after = tif.imread(d / 'unorm/probability.tif')
    exact = (u.astype('f8') / 65535).astype('f4')
    check(after, exact, 0)
    target = np.rint(exact * 255).astype('u1')
    return dict(n=int(u.size), before_wrong_u8=count(before != target),
                before_saturated=count(before == 255),
                after_wrong_u8=count(np.rint(after * 255) != target),
                after_wrong_float32=count(after != exact))


def test_support(d, maps, supervised):
    # Reuse the annotation footprint as an artificial missingness pattern.
    # No support masks or truth labels enter the ordinary prediction path.
    support = np.ones((3, *SHAPE), bool)
    support[0] = supervised
    support[1, :, :256] = False
    support[2, :100, :] = False
    a = maps.copy()
    a[1, ~support[1]] = np.nan
    entries = []
    for i, p in enumerate(a):
        np.save(d / f'p{i}.npy', p)
        tile = dict(path=f'p{i}.npy')
        if i != 1:
            np.save(d / f'm{i}.npy', support[i])
            tile['mask'] = f'm{i}.npy'
        entries.append(dict(name=str(i), scale=1, tiles=[tile]))
    config = make_recipe(d, entries, 2)
    ink.fuse(config, d / 'support', rows=65)
    observed = support.sum(axis=0)
    result = tif.imread(d / 'support/probability.tif')
    source_count = tif.imread(d / 'support/sources.tif')
    expected = np.ma.average(np.ma.masked_array(maps, mask=~support), axis=0).filled(np.nan)
    expected[observed < 2] = np.nan
    check(result, expected)
    np.testing.assert_array_equal(observed, source_count)
    filled = np.where(support, maps, 0).mean(axis=0)
    return result, dict(before_naive_quorum_violations=count(observed < 2),
        before_zero_fill_errors=count((observed >= 2) & (abs(filled-expected) > 1e-7)),
        after_quorum_violations=count((observed < 2) & np.isfinite(result)),
        after_count_errors=count(observed != source_count),
        after_value_errors=count(~np.isclose(result, expected, atol=1e-7, rtol=0, equal_nan=True)))


def test_pyramid(d, masked):
    a = masked[:1021, :1019]
    np.save(d / 'odd.npy', a)
    ink.pyramid(d / 'odd.npy', d / 'export', levels=5)
    records = []
    with tif.TiffFile(d / 'export/pyramid.tif') as f:
        assert len(f.series[0].levels) == 6 and f.is_bigtiff
        for lv, sub in enumerate(f.series[0].levels):
            b = sub.asarray()
            s = 2**lv
            # Recompute each cell independently from native pixels.
            padded = np.pad(a.astype('f8'), ((0, -len(a) % s), (0, -a.shape[1] % s)),
                            constant_values=np.nan)
            block = padded.reshape(b.shape[0], s, b.shape[1], s)
            ref = np.ma.masked_invalid(block).mean(axis=(1, 3)).filled(np.nan)
            naive = np.nan_to_num(block).mean(axis=(1, 3))
            err = check(b, ref)
            records.append(dict(level=lv, shape=list(b.shape), max_error=err,
                before_zero_fill_errors=count(~np.isclose(naive, ref, atol=1e-7, rtol=0)),
                after_errors=count(~np.isclose(b, ref, atol=1e-7, rtol=0, equal_nan=True))))
    return records


def test_queue(d, spread, p, y, use):
    ink.queue(d / 'equal/disagreement.tif', d / 'queue', side=128, limit=8)
    with (d / 'queue/review.csv').open() as f:
        rows = list(csv.DictReader(f))
    boxes = [(int(r['y0']), int(r['x0'])) for r in rows]
    scores = spread.astype('f8').reshape(8, 128, 8, 128).mean(axis=(1, 3))
    order = np.argsort(-scores.ravel(), kind='stable')[:8]
    assert boxes == [(128*(k//8), 128*(k%8)) for k in order]
    assert len(set(boxes)) == 8

    def stats(positions):
        selected = np.zeros(SHAPE, bool)
        for i, j in positions:
            selected[i:i+128, j:j+128] = True
        errors = ((p >= 0.5) != y) & selected & use
        return dict(pixels=count(selected), mean_spread=float(spread[selected].mean()),
                    errors=count(errors), supervised=count(use & selected),
                    error_fraction=count(errors)/count(use & selected))
    # Each cell has probability 8/64 under uniform sampling without replacement.
    # This gives the exact expected count without picking a favorable random seed.
    expected_errors = count(((p >= 0.5) != y) & use) * 8 / 64
    expected_support = count(use) * 8 / 64
    return dict(before_row_major=stats([(0, j*128) for j in range(8)]),
                uniform_expected_errors=expected_errors, uniform_expected_support=expected_support,
                after_ranked=stats(boxes), identical_to_independent_top8=True)


def test_trace(d, p, y, use):
    ink.trace(d / 'equal/probability.tif', d / 'trace', threshold=0.5, grow=0.45, area=32)
    result = tif.imread(d / 'trace/ink.tif') > 0
    labels = tif.imread(d / 'trace/regions.tif')
    # A separate implementation propagates seeds then filters by OpenCV area.
    propagated = ndimage.binary_propagation(p >= 0.5, mask=p >= 0.45,
                                            structure=np.ones((3, 3)))
    _, regions, stats, _ = cv2.connectedComponentsWithStats(propagated.astype('u1'),
                                                             connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 32
    keep[0] = False
    expected = keep[regions]
    np.testing.assert_array_equal(expected, result)
    np.testing.assert_array_equal(labels != 0, expected)
    with (d / 'trace/regions.csv').open() as f:
        boxes = sorted((int(r['x0']), int(r['y0']), int(r['x1'])-int(r['x0']),
                        int(r['y1'])-int(r['y0']), int(r['pixels'])) for r in csv.DictReader(f))
    assert boxes == sorted(map(tuple, stats[keep]))
    return dict(before_threshold=measure(p >= 0.5, y, use), after_hysteresis=measure(result,y,use),
                added=count(result & (p < 0.5)), removed=count(~result & (p >= 0.5)),
                components=len(boxes), mask_mismatches=count(result != expected), box_errors=0)


def test_crop(case, inputs, tiles, root, profiles):
    folder = tiles / case
    config = folder / 'recipe.json'
    assert json.loads(config.read_text()) == predict.tile_recipe()
    d = root / case
    d.mkdir()
    labels = inputs / case / 'inklabels.npy'
    supervision = inputs / case / 'supervision.npy'
    y = np.load(labels) > 0
    use = np.load(supervision) > 0
    assert (count(use), count(y & use)) == {
        'PHerc0500P2': (791774, 140034), 'PHerc0841': (801675, 179810)}[case]
    maps = mosaic_reference(folder, True)
    naive = mosaic_reference(folder, False).mean(axis=0)
    files = sorted(folder.glob('*.npy'))
    assert len(files) == 27
    data = dict(role='calibration' if not profiles else 'transfer',
                input_sha256={k:sha(inputs/case/k) for k in
                              ('pooled.npy','supervision.npy','inklabels.npy')},
                tile_sha256={f.name:sha(f) for f in files})
    data['I01'] = test_encoding(d, maps)
    ink.fuse(config, d / 'equal', rows=71)
    probability = d / 'equal/probability.tif'
    p = tif.imread(probability)
    ref = maps.mean(axis=0).astype('f4')
    check(p, ref)
    # Isolate output precision on identical, already assembled source planes.
    simple = maps.astype('f4')
    before = villa.merge_soft_mean_chunk(list(simple)) / 255.0
    entries = []
    for i, a in enumerate(simple):
        np.save(d / f'member{i}.npy', a)
        entries.append(dict(name=str(i), scale=1, tiles=[dict(path=f'member{i}.npy')]))
    ink.fuse(make_recipe(d, entries), d / 'direct')
    direct = tif.imread(d / 'direct/probability.tif')
    expected = simple.mean(axis=0, dtype='f8').astype('f4')
    check(direct, expected, 0)
    data['I02'] = dict(n=int(direct.size), before_mae=float(np.abs(before-expected).mean()),
                       before_class_changes=count((before >= .5) != (expected >= .5)),
                       after_class_changes=count((direct >= .5) != (expected >= .5)),
                       after_float32_errors=count(direct != expected))
    masked, data['I03'] = test_support(d, maps, use)
    if not profiles:
        ink.learn(config, labels, supervision, d / 'weights')
        profiles['weights'] = d / 'weights/weights.json'
        ink.fit(probability, labels, supervision, d / 'cutoff')
        profiles['cutoff'] = d / 'cutoff/cutoff.json'
        prec, rec, th = precision_recall_curve(y[use], p[use])
        f1 = 2*prec[:-1]*rec[:-1] / np.maximum(prec[:-1]+rec[:-1], 1e-15)
        assert abs(float(f1.max()) - json.loads(profiles['cutoff'].read_text())['f1']) < 1e-12
    ink.fuse(config, d / 'weighted', weights=profiles['weights'])
    weighted = tif.imread(d / 'weighted/probability.tif')
    factors = json.loads(profiles['weights'].read_text())['weights']
    ref_weighted = np.average(maps, weights=[factors[f'depth_{z}'] for z in [3,4,5]], axis=0)
    data['I04'] = dict(before_brier=brier(p,y,use), after_brier=brier(weighted,y,use),
                       changed_decisions=count(use & ((p >= .5) != (weighted >= .5))),
                       reference_max_error=check(weighted, ref_weighted))
    data['I05'] = dict(before_uniform_jump=seam_jump(naive), after_feather_jump=seam_jump(p),
                       before_brier=brier(naive,y,use), after_brier=brier(p,y,use),
                       reference_max_error=check(p, ref))
    spread = tif.imread(d / 'equal/disagreement.tif')
    disagree = (maps.max(axis=0) >= .5) & (maps.min(axis=0) < .5)
    split = tif.imread(d / 'equal/split.tif')
    np.testing.assert_array_equal(split, disagree.astype('u1')*255)
    errors = ((p >= 0.5) != y) & use
    data['I06'] = dict(before_single_mean_spreads=0, after_defined=count(np.isfinite(spread)),
                       conflicting_depth_classes=count(disagree), split_errors=count((split == 255) != disagree),
                       supervised_conflicts=count(disagree & use), labeled_errors_on_conflicts=count(errors & disagree),
                       supervised_unanimous=count(~disagree & use), labeled_errors_on_unanimous=count(errors & ~disagree),
                       reference_max_error=check(spread,maps.std(axis=0)))
    data['I07'] = test_pyramid(d, masked)
    data['I08'] = test_queue(d, spread, p, y, use)
    ink.trace(probability, d / 'binary', profile=profiles['cutoff'])
    adjusted = tif.imread(d / 'binary/ink.tif') != 0
    cutoff = json.loads(profiles['cutoff'].read_text())['threshold']
    np.testing.assert_array_equal(adjusted, p >= cutoff)
    data['I09'] = dict(threshold=cutoff, before=measure(p >= .5,y,use), after=measure(adjusted,y,use))
    data['I10'] = test_trace(d, p, y, use)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'tiles', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    assert sha(villa.__file__) == MERGE_SHA
    assert sha(infer.__file__) == '32d1fcb5900a38a10103e6162e8dd8a97d9ab0f2f791e8e251fcdbaa55285522'
    versions = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__,
                    opencv=cv2.__version__, tifffile=tif.__version__)
    evidence = dict(base=BASE, merge_sha256=MERGE_SHA, infer_sha256=sha(infer.__file__),
                    reader_sha256=predict.READER, device='cpu', versions=versions)
    with tempfile.TemporaryDirectory() as tmp:
        profiles = {}
        for case in predict.CASES:
            evidence[case] = test_crop(case, args.inputs, args.tiles, Path(tmp), profiles)
            print(case, 'I01-I10 passed', flush=True)
        for key, path in profiles.items():
            evidence[key] = json.loads(path.read_text())
    with args.output.open('x') as out:
        json.dump(evidence,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
