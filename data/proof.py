"""Eight-crop challenge for the original samplers and optional adaptive policies."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from vc_reader.reader import create_group
from vesuvius.ink_detection.data.patch_finding_default import labeled_patch_coverage
from vesuvius.ink_detection.volume_io import open_volume

from adaptive import FrozenBank, batches, improve_cover, local_controls, pack, pooled_tiles, read_villa
from example_bank import create
from select_ink import Box, controls, cover, density, grid, isolate, plan, represent, weights
from replay import check_bank, visit, match_cost
from challenge import coverage, revisions

ORIGINS = {"PHerc0841-A": (21,19), "PHerc0841-B": (3,24), "PHerc0500P2-A": (34,9),
           "PHerc0500P2-B": (24,16), "PHerc0500P2-C": (34,0)}
HEADERS = [
    ("Exact supervised ink density", "128 px windows, >=80% support and >=10% ink",
     "Selections below the requested ink density", "Villa labeled_patch_coverage bounding rectangles"),
    ("Exclude the full input and a 16 px square margin around reserved data", "Training split only",
     "Fields violating the reserved margin and surviving supervised ink", "Any trainable pixel inside a field"),
    ("Best seed plus up to twelve single-window exchanges", "Known annotations, budgets 4, 8, 12, 16",
     "Distinct supervised ink pixels, disjoint ties count as ties", "Marginal coverage and disjoint density ranking"),
    ("Prioritize smaller 8-connected supervised regions", "One slot per component",
     "Regions touched and regions reaching their largest allowed support", "Equal-budget marginal ink coverage"),
    ("Spatially constrained CT matching", "Eight 96 px anchors, 12 even-indexed planes for fitting",
     "Mean withheld odd-plane distance and mean XY separation", "Nearest assignment and unrestricted CT assignment"),
    ("Reciprocal visit weighting", "48 high-density windows, fixed Reader threshold 128",
     "Absolute error in duplicated-pixel disagreement fraction", "Direct supervised union of identical Reader predictions"),
    ("Pool each requested native block once", "Four source planes per pooled plane, cropped CT",
     "Full native XY blocks needed and exact byte matches", "All 64 blocks and per-window block requests"),
    ("Order batches by shared reads then exchange across batches", "Same 48 windows, eight per batch",
     "Distinct chunk addresses summed over batches and identical Villa reads", "Row order, column order and greedy scheduling"),
    ("Choose smaller read-only compressed layout", "48 dense fields or sparse disjoint fields",
     "Archive bytes including index, all sampled arrays restored", "Same DEFLATE codec applied independently to each field"),
    ("Transactional revisions shared by sampled windows", "Controlled local edits only",
     "Conflicting writers, stale retries and unchanged rollback", "Value-only edit after undo")
]


def timed(job):
    start = perf_counter_ns()
    result = job()
    return result, round((perf_counter_ns()-start)/1e6, 3)


def distinct(boxes, budget):
    chosen = []
    for b in boxes:
        if all(abs(a.y-b.y) >= b.h or abs(a.x-b.x) >= b.w for a in chosen):
            chosen.append(b)
        if len(chosen) == budget:
            break
    return chosen


def selection(ink, sup, val, score, r):
    candidates = grid(sup.shape)
    target = ink & sup
    ratio = [b for b in candidates if sup[b.roi].mean() >= 0.8]
    rect = [b for b in ratio if labeled_patch_coverage(ink[b.roi]) >= 0.1]
    pool = density(candidates,ink,sup)
    assert pool == [b for b in ratio if target[b.roi].mean() >= 0.1]
    assert set(pool).issubset(rect)
    r["D01"] = dict(eligible=len(ratio), before=len(rect), after=len(pool),
                    below_before=len(set(rect)-set(pool)), below_after=0)
    train = sup & ~val
    mixed = [b for b in candidates if train[b.roi].any()]
    allowed = isolate(mixed,val,16)
    danger = ndimage.maximum_filter(val, size=33, mode="constant")
    assert allowed == [b for b in mixed if not danger[b.roi].any()]
    r["D02"] = dict(before=len(mixed),after=len(allowed),violations_before=len(mixed)-len(allowed),
                    violations_after=int(sum(danger[b.roi].any() for b in allowed)),
                    train_ink=int((train & ink).sum()), retained_ink=coverage(train & ink,allowed))
    ranked = sorted(pool,key=lambda b:-int(target[b.roi].sum()))
    assert len(ranked)>=48
    sparse = distinct(ranked,16)
    original = cover(pool,target,16)
    r["D03"] = {}
    for cap in (4,8,12,16):
        picked = improve_cover(pool,target,cap)
        results = {}
        for tag, rows in [("disjoint",sparse[:cap]),("greedy",original[:cap]),("refined",picked)]:
            union = (visit(rows,sup.shape)>0) & target
            assert len(set(rows)) == len(rows) <= cap
            n = coverage(target,rows)
            assert n == union.sum()
            results[tag] = dict(used=len(rows), ink=n, missed_by_reader=int((union & (score < 128)).sum()))
        r["D03"][str(cap)] = results
        if cap == 12:
            review = picked
    labels,n = ndimage.label(target,np.ones((3,3)))
    def maxima(boxes):
        return np.maximum.reduce([np.bincount(labels[b.roi].ravel(),minlength=n+1)[1:] for b in boxes])
    best = maxima(candidates)
    old = maxima(cover(candidates,target,n))
    new = maxima(represent(candidates,target,n))
    r["D04"] = dict(regions=n, possible=best.tolist(), greedy=old.tolist(), chosen=new.tolist())
    return ranked[:48], sparse[:12], review


def controls_audit(ct, ink,sup,score):
    boxes = grid(ink.shape,96,32)
    eligible = density(boxes,ink,sup)
    anchors = sorted(eligible,key=lambda b:-int((sup[b.roi] & ink[b.roi]).sum()))[:8]
    negatives = [b for b in boxes if sup[b.roi].all() and not ink[b.roi].any()]
    assert len(anchors)==8 and len(negatives)>=8
    xy = lambda rows: np.array([(b.y,b.x) for b in rows])
    _, idx = linear_sum_assignment(cdist(xy(anchors),xy(negatives)))
    nearby = [negatives[j] for j in idx]
    even = ct[::2]
    # Compare against a scalar mean matching control on exactly the same even planes.
    def means(rows):
        return np.array([even[(slice(None),*b.roi)].mean() for b in rows])
    _, idx = linear_sum_assignment(abs(means(anchors)[:,None]-means(negatives)[None,:]))
    scalar = [negatives[j] for j in idx]
    unconstrained = controls(even, boxes, anchors, ink, sup)
    result = dict(anchors=len(anchors), available=len(negatives))
    for label, rows in [("nearest",nearby), ("scalar",scalar), ("unrestricted",unconstrained),
                        ("limited",local_controls(even,boxes,anchors,ink,sup,1.5))]:
        assert len(set(rows)) == 8 and set(rows).issubset(negatives)
        distance = np.linalg.norm(xy(anchors)-xy(rows),axis=1).mean()
        unique = visit(rows,ink.shape)>0
        result[label] = dict(xy=float(distance), fit=match_cost(even,anchors,rows),
                             test=match_cost(ct[1::2],anchors,rows), unique_pixels=int(unique.sum()),
                             reader_false_positives=int((unique & (score>=128)).sum()))
    return result


def weight_control(score, ink, sup, boxes):
    err = (ink != (score >= 128)) & sup
    visits = visit(boxes, sup.shape)
    w = weights(boxes,sup)
    selected = visits>0
    direct = float(err[selected & sup].mean())
    weighted = sum(w[b.roi][err[b.roi]].sum() for b in boxes) / sum(w[b.roi].sum() for b in boxes)
    assert abs(direct-weighted) < 1e-12
    return dict(unique_valid=int(sup[selected].sum()), unique_errors=int(err[selected].sum()),
                repeated_valid=int(visits[sup].sum()), repeated_errors=int(visits[err].sum()),
                weighted_rate=float(weighted), max_repeats=int(visits.max()))


def native_control(args, name, vol, review):
    case = name.split("-")[0]
    depth, z0 = (118,9) if case=="PHerc0500P2" else (109,4)
    if name not in ORIGINS:
        native = np.load(args.inputs/name/"native.npy",mmap_mode="r")
    opened = []
    def block(y,x):
        opened.append((y,x))
        if name not in ORIGINS:
            return native[:,y:y+128,x:x+128]
        i,j = ORIGINS[name]
        patt = f"{case}/segments/*/surface-volumes/*.zarr/2/0/{i+y//128}/{j+x//128}"
        paths = list((args.extra/"chunks").glob(patt))
        if not paths and args.cache:
            paths = list((args.cache/"raw").glob(patt))
        if len(paths)!=1:
            raise FileNotFoundError("require the fixed level-2 chunk set in EXTRA/chunks or CACHE/raw")
        return np.fromfile(paths[0],"u1").reshape(depth,128,128)
    actual = pooled_tiles(block,review,z0)
    assert len(set(opened)) == len(opened)
    diffs = sum(int((a != vol[(slice(None),*b.roi)]).sum()) for a,b in zip(actual,review,strict=True))
    assert not diffs
    return dict(full=64, repeated=sum(len(list(b.blocks(128))) for b in review), shared=len(opened),
                sampled=len(review), checked_values=sum(a.size for a in actual), differences=diffs, depth=depth)


def villa_schedule(folder,vol,rows,r,timing):
    path = folder/"volume.zarr"
    x = create_group(path).create_array("0",shape=vol.shape,chunks=(24,128,128),dtype=vol.dtype)
    x[...] = vol
    del x
    def split(ids):
        return [ids[i:i+8] for i in range(0,len(ids),8)]
    def schedule(method):
        if method == "refined":
            return batches(rows)
        if method == "greedy":
            return list(plan(rows))
        return split(sorted(range(len(rows)), key=lambda j: rows[j] if method=="row" else (rows[j].x,rows[j].y)))
    cached = schedule("refined")
    def read(method):
        volume = open_volume(path,0)
        order = cached if method=="cached" else schedule(method)
        seen = []
        for i,got in read_villa(volume,rows,order):
            seen.append(i)
            assert np.array_equal(got,vol[(slice(None),*rows[i].roi)])
        assert sorted(seen)==list(range(len(rows)))
    results = dict(verified=len(rows))
    for method in ("row","column","greedy","refined"):
        order = schedule(method)
        results[method] = sum(len({k for i in batch for k in rows[i].blocks(128)}) for batch in order)
        read(method)
    methods = ["row","refined","cached"]
    timing["D08"] = {m:[] for m in methods}
    for j in range(6):
        for method in methods[j%3:]+methods[:j%3]:
            timing["D08"][method].append(timed(lambda:read(method))[1])
    r["D08"] = results


def archives(root,vol,ink,sup,dense,sparse,r,timing):
    r["D09"],timing["D09"]={},{}
    for key,rows in [("sparse",sparse),("dense",dense)]:
        path = root/(key+".sqlite")
        bank = create(path,vol,rows,ink,sup)
        archive = root/(key+".zip")
        info,elapsed = timed(lambda:pack(bank,archive))
        frozen = FrozenBank(archive)
        check_bank(frozen,vol,ink,sup)
        info.update(samples=len(rows), sqlite=path.stat().st_size, raw=len(rows)*25*128**2)
        r["D09"][key] = info
        timing["D09"][key] = dict(build_ms=elapsed)
    return revisions(bank,path,vol,ink,sup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","extra","original","work"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--cache",type=Path)
    args = parser.parse_args()
    args.work.mkdir()
    report = {f"D{i:02}":dict(method=a,condition=b,measurement=c,reference=d,cases={})
              for i,(a,b,c,d) in enumerate(HEADERS,1)}
    timings = {}
    for name in ["PHerc0009B","PHerc0500P2","PHerc0841",*sorted(ORIGINS)]:
        loc = args.extra/"inputs"/name if name in ORIGINS else args.inputs/name
        def array(key):
            return np.load(loc/(key+".npy"), mmap_mode="r",allow_pickle=False)
        score_path = (args.extra/"scores"/(name+".npy") if name in ORIGINS
                      else args.original/"training/scores"/(name+"-native_state.npy"))
        score = np.load(score_path,mmap_mode="r",allow_pickle=False)
        vol = array("pooled")
        ink,sup,val = [array(k)>0 for k in ("inklabels","supervision","validation")]
        assert vol.shape == (24,1024,1024) and score.shape == ink.shape == sup.shape == val.shape
        r,timing = {},{}
        dense,sparse,review = selection(ink,sup,val,score,r)
        r["D01"]["sha256"] = {key:hashlib.sha256(array(key)).hexdigest()
                                 for key in ("pooled","supervision","validation","inklabels")}
        r["D05"] = controls_audit(vol,ink,sup,score)
        r["D06"] = weight_control(score,ink,sup,dense)
        r["D06"]["reader_sha256"] = hashlib.sha256(score).hexdigest()
        r["D07"] = native_control(args,name,vol,review)
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            villa_schedule(Path(tmp),vol,dense,r,timing)
            r["D10"] = archives(Path(tmp),vol,ink,sup,dense,sparse,r,timing)
        for key in report:
            report[key]["cases"][name] = r[key]
        timings[name] = timing
        print(name,"complete",flush=True)
    for filename,content in [("proof",report),("proof_times",timings)]:
        (args.work/(filename+".json")).write_text(json.dumps(content,allow_nan=False,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    main()
