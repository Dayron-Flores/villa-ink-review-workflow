"""Measure region continuity, SVG geometry and blind review controls on real maps."""
import argparse
import csv
import ctypes as C
import hashlib
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy import ndimage
import tifffile as tif

import ink
import production


def render_alpha(path):
    """Render a trusted local fixture with Linux librsvg, independent of the exporter."""
    rsvg = C.CDLL('librsvg-2.so.2')
    pixbuf = C.CDLL('libgdk_pixbuf-2.0.so.0')
    obj = C.CDLL('libgobject-2.0.so.0')
    ptr = C.c_void_p

    def func(f, result, *args):
        f.restype = result
        f.argtypes = args
        return f

    release = func(obj.g_object_unref, None, ptr)
    create = func(rsvg.rsvg_handle_new_from_file, ptr, C.c_char_p, ptr)
    handle = create(bytes(path), None)
    if not handle:
        raise ValueError('Could not open vector image')
    try:
        image = func(rsvg.rsvg_handle_get_pixbuf, ptr, ptr)(handle)
        if not image:
            raise ValueError('Could not rasterize vector image')
        try:
            def field(name):
                return func(getattr(pixbuf, 'gdk_pixbuf_get_'+name), C.c_int, ptr)(image)
            w, h, stride = field('width'), field('height'), field('rowstride')
            assert field('n_channels') == 4 and field('has_alpha') and field('bits_per_sample') == 8
            pixels = func(pixbuf.gdk_pixbuf_get_pixels, ptr, ptr)(image)
            raw = C.string_at(pixels, stride*(h-1)+w*4)
            return np.ndarray((h,w,4), dtype='u1', buffer=raw, strides=(stride,4,1))[...,3].copy()
        finally:
            release(image)
    finally:
        release(handle)


def contour_control(mask, path):
    """Conventional contour vertices trace pixel centers. Test direct SVG transfer."""
    contours, hierarchy = cv2.findContours(mask.astype('u1'), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for c in contours:
        parts.append('M' + ' '.join(f'{x} {y}' for x,y in c[:,0,:]) + 'Z')
    h,w = mask.shape
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                    f'shape-rendering="crispEdges"><path fill-rule="evenodd" '
                    f'd="{"".join(parts)}"/></svg>')
    return render_alpha(path)


def connected(mask, min_area):
    labeled, n = ndimage.label(mask, structure=np.ones((3,3)))
    areas = np.bincount(labeled.ravel())
    allowed = areas >= min_area
    allowed[0] = False
    ids = np.where(allowed, np.cumsum(allowed), 0)[labeled]
    return ids, n


def region_checks(d, source, mask):
    reference, full = connected(mask, 1)
    filtered, _ = connected(mask, 128)
    results = []
    for rows in (32,65,128,256):
        out = d / ('r'+str(rows))
        production.regions(source, out, rows=rows)
        observed = tif.imread(out / 'regions.tif')
        np.testing.assert_array_equal(observed, reference)
        info = json.loads((out / 'summary.json').read_text())
        fragmented = 0
        early = np.zeros_like(mask)
        for top in range(0, len(mask), rows):
            ids, n = connected(mask[top:top+rows], 128)
            fragmented += n
            early[top:top+rows] = ids > 0
        assert fragmented == info['provisional'] and info['components'] == full
        production.regions(source, d / f'f{rows}',
                           rows=rows, area=128)
        corrected = tif.imread(d / f'f{rows}/regions.tif')
        np.testing.assert_array_equal(corrected, filtered)
        with (out / 'regions.csv').open() as f:
            entries = list(csv.DictReader(f))
        assert len(entries) == full
        areas = np.bincount(reference.ravel())
        for key,(item,(y,x)) in enumerate(zip(entries, ndimage.find_objects(reference)), 1):
            values = [int(item[k]) for k in ('id','pixels','y0','x0','y1','x1')]
            assert values == [key,areas[key],y.start,x.start,y.stop,x.stop]
        results.append(dict(rows=rows, before_fragments=fragmented, after_components=full,
            before_filtered_pixel_errors=int((early != (filtered > 0)).sum()),
            after_filtered_pixel_errors=int((corrected != filtered).sum()),
            after_id_errors=int((observed != reference).sum())))
    return results


def vector_checks(d, mask):
    production.overlay(d / 'r128/regions.tif', d / 'export')
    path = d / 'export/overlay.svg'
    reference = mask.astype('u1')*255
    alpha = render_alpha(path)
    np.testing.assert_array_equal(alpha, reference)
    plain = contour_control(mask, d / 'baseline.svg')
    ids = tif.imread(d / 'r128/regions.tif')
    sizes = np.bincount(ids.ravel())
    paths = ET.parse(path).getroot().findall('{http://www.w3.org/2000/svg}path')
    assert len(paths) == len(sizes)-1
    # Check every selectable object independently, including 1-pixel objects.
    errors = 0
    template = ET.parse(path).getroot()
    for element in list(template):
        template.remove(element)
    single = d / 'single.svg'
    for k,obj in enumerate(paths,1):
        assert obj.attrib['id'] == f'region-{k}' and int(obj.attrib['data-pixels']) == sizes[k]
        template.append(obj)
        ET.ElementTree(template).write(single)
        errors += int(np.count_nonzero(render_alpha(single) != ((ids == k).astype('u1')*255)))
        template.remove(obj)
    assert errors == 0
    return dict(n=int(mask.size), foreground=int(mask.sum()), objects=len(paths),
                before_wrong_alpha=int(np.count_nonzero(plain != reference)),
                after_wrong_alpha=int(np.count_nonzero(alpha != reference)),
                per_object_errors=errors, svg_bytes=path.stat().st_size)


def ranking_checks(d, target):
    p = tif.imread(d / 'fixed/probability.tif')
    split = tif.imread(d / 'fixed/split.tif') == 255
    spread = tif.imread(d / 'fixed/disagreement.tif')
    k = int(split.sum())
    margin = np.abs(p.astype('f8')-.5)
    low = np.zeros_like(split)
    low.ravel()[np.argsort(margin.ravel(),kind='stable')[:k]] = True

    def rank(grid):
        score = grid.astype('f8').reshape(8,128,8,128).mean(axis=(1,3))
        return np.argsort(score.ravel(),kind='stable')

    order_margin, order_spread = rank(margin), rank(-spread)
    # Ground truth is loaded only after both pixel and block ranks are frozen.
    y = np.load(target / 'inklabels.npy') > 0
    use = np.load(target / 'supervision.npy') > 0
    errors = ((p >= .5) != y) & use
    def eval_pixels(select):
        return dict(n=int(select.sum()), labeled=int((select & use).sum()),
                    errors=int((select & errors).sum()))

    pixel = dict(depth_split=eval_pixels(split), low_margin=eval_pixels(low),
                 extra_conflicts=eval_pixels(split & ~low),
                 low_margin_only=eval_pixels(low & ~split))

    def eval_cells(order, budget):
        selected = np.zeros(64, bool)
        selected[order[:budget]] = True
        return eval_pixels(selected.reshape(8,8).repeat(128,0).repeat(128,1))

    windows = []
    for budget in (4,8,16):
        windows.append(dict(budget=budget,depth_spread=eval_cells(order_spread,budget),
                       low_margin=eval_cells(order_margin,budget),
                       uniform_expected_errors=float(errors.sum())*budget/64))
    return pixel, windows


def controls(d, target, folder, p):
    """Check precision, interrupted inference and alternative fusion controls."""
    import replay
    from vesuvius.ink_detection.preprocessing import merge_predictions as villa
    planes = replay.mosaic_reference(folder, True)
    source = planes[1]
    y = np.load(target / 'inklabels.npy') > 0
    use = np.load(target / 'supervision.npy') > 0
    # Compare storing a probability as a byte to an explicit full-range uint16.
    a = np.rint(source*65535).astype('u2')
    tif.imwrite(d / 'archive.tif', a)
    cfg = replay.make_recipe(d, [dict(name='reader', scale=65535,
                                      tiles=[dict(path='archive.tif')])])
    ink.fuse(cfg, d / 'restored')
    restored = tif.imread(d / 'restored/probability.tif')
    byte = np.rint(source*255)/255
    info = dict(I01=dict(before_byte_mae=float(np.abs(byte-source).mean()),
                         after_uint16_mae=float(np.abs(restored-source).mean()),
                         worst_uint16=float(np.abs(restored-source).max())))
    # Probability ranking survives an export and reload, even close to a cutoff.
    stack = planes.astype('f4')
    reference = stack.mean(axis=0,dtype='f8').astype('f4')
    old = villa.merge_soft_mean_chunk(list(stack))/255
    entries = []
    for i, member in enumerate(stack):
        np.save(d/f'source{i}.npy', member)
        entries.append(dict(name=str(i),scale=1,tiles=[dict(path=f'source{i}.npy')]))
    ink.fuse(replay.make_recipe(d,entries), d/'precise')
    actual = tif.imread(d/'precise/probability.tif')
    info['I02'] = [dict(threshold=t,
                       before=int(np.count_nonzero((old >= t) != (reference >= t))),
                       after=int(np.count_nonzero((actual >= t) != (reference >= t))))
                   for t in (.4,.45,.5,.55,.6)]
    # Simulate the loss of two overlapping tiles without changing any pixel.
    recipe = json.loads((folder/'recipe.json').read_text())
    for i,entry in enumerate(recipe['sources']):
        if i < 2:
            entry['tiles'].pop(4)
        for tile in entry['tiles']:
            tile['path'] = str((folder/tile['path']).resolve())
    ink.write_json(d/'interrupted.json',recipe)
    ink.fuse(d/'interrupted.json', d/'interrupted')
    missing = tif.imread(d/'interrupted/probability.tif')
    observed = tif.imread(d/'interrupted/sources.tif')
    valid = np.ones_like(use)
    valid[384:640,384:640] = False
    assert np.array_equal(np.isfinite(missing),valid)
    assert np.array_equal(observed, np.where(valid,3,1))
    info['I03'] = dict(files_missing=2, before_unqualified=int((~valid).sum()),
                       after_unqualified=int(np.isfinite(missing[~valid]).sum()),
                       valid_retained=int(np.isfinite(missing).sum()),
                       unqualified_labeled=int((~valid & use).sum()))
    # Check whether switching to one depth already captures the benefit.
    info['I04'] = dict(single_depth_brier=[replay.brier(plane,y,use) for plane in planes])
    # Hard cuts at the midline are another common alternative to feathering.
    hard = np.zeros_like(planes)
    for i,z in enumerate([3,4,5]):
        for top in [0,320,640]:
            for left in [0,320,640]:
                y0,y1 = (32 if top else 0),(352 if top<640 else 384)
                x0,x1 = (32 if left else 0),(352 if left<640 else 384)
                patch = np.load(folder/f'{z}-{top}-{left}.npy')
                hard[i,top+y0:top+y1,left+x0:left+x1] = patch[y0:y1,x0:x1]
    def hard_edge_jump(a):
        return float(np.mean([np.abs(b[[352,672]]-b[[351,671]]).mean() for b in (a,a.T)]))
    info['I05'] = dict(hard_jump=hard_edge_jump(hard.mean(axis=0)), feather_jump=hard_edge_jump(p),
                       hard_cut_brier=replay.brier(hard.mean(axis=0),y,use),
                       feather_brier=replay.brier(p,y,use))
    # A stronger pyramid control ignores NaN but gives equally weighted votes to
    # partial child cells. Our export retains the native observation counts.
    masked = p[:1021,:1019].copy()
    masked[~use[:1021,:1019]] = np.nan
    np.save(d/'footprint.npy',masked)
    ink.pyramid(d/'footprint.npy',d/'pyramid',levels=5)
    wrong = []
    naive = np.ma.masked_invalid(masked.astype('f8'))
    with tif.TiffFile(d/'pyramid/pyramid.tif') as f:
        for i in range(1,6):
            observed = f.series[0].levels[i].asarray()
            def reduce(source, size):
                padded = np.pad(source, ((0,-source.shape[0]%size),(0,-source.shape[1]%size)),
                                constant_values=np.nan)
                cells = padded.reshape(observed.shape[0],size,observed.shape[1],size)
                return np.ma.masked_invalid(cells).mean(axis=(1,3))
            naive = reduce(naive.filled(np.nan),2)
            exact = reduce(masked.astype('f8'),2**i).filled(np.nan)
            def errors(values):
                return int((~np.isclose(values,exact,atol=1e-7,rtol=0,equal_nan=True)).sum())
            wrong.append(dict(level=i,before=errors(naive.filled(np.nan)),after=errors(observed)))
    info['I07'] = wrong
    return info


def run(inputs, tiles, checkpoint, output):
    import depth_plan
    result = {}
    # Fit the single-depth budget from calibration labels alone.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = inputs/'PHerc0500P2'
        depth_plan.choose(tiles/'PHerc0500P2/recipe.json',src/'inklabels.npy',
                          src/'supervision.npy',base/'plan')
        profile = base/'plan/selection.json'
        selected = json.loads(profile.read_text())['start']
        case = 'PHerc0841'
        depth_plan.apply(profile, inputs, case, checkpoint, base/'reduced')
        members = sorted((base/'reduced'/case).glob('*.npy'))
        assert len(members) == 9
        for member in members:
            assert member.read_bytes() == (tiles/case/member.name).read_bytes()
        reduced = tif.imread(base/'reduced/map/probability.tif')
        use = np.load(inputs/case/'supervision.npy') > 0
        y = np.load(inputs/case/'inklabels.npy') > 0
        direct_loss = float(np.mean((reduced[use].astype('f8')-y[use])**2))
    for case in ('PHerc0500P2','PHerc0841'):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ink.fuse(tiles / case / 'recipe.json', d / 'fixed', rows=128)
            source = d / 'fixed/probability.tif'
            p = tif.imread(source)
            mask = p >= .5
            out = {'probability_sha256':hashlib.sha256(p.tobytes()).hexdigest()}
            out.update(controls(d, inputs/case, tiles/case, p))
            out['I06'],out['I08'] = ranking_checks(d, inputs / case)
            out['I09'] = region_checks(d, source, mask)
            out['I10'] = vector_checks(d, mask)
            result[case] = out
            print(case,'production checks passed')
    calibration, transfer = result.values()
    best = int(np.argmin(calibration['I04']['single_depth_brier']))
    for case in result.values():
        case['I04']['source_selected_depth'] = best+3
        case['I04']['source_selected_brier'] = case['I04']['single_depth_brier'][best]
    assert selected == best+3
    assert abs(direct_loss-transfer['I04']['source_selected_brier']) < 1e-8
    transfer['I04'].update(forwards_before=27,forwards_after=len(members),
                          byte_identical_tiles=len(members),direct_brier=direct_loss)
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','tiles','checkpoint','output'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
