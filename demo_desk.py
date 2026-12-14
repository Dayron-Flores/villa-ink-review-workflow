"""Exercise the local review workflow with deliberate edits on a disposable copy."""
from pathlib import Path
import json
import argparse
import numpy as np
import tifffile
from desk import prepare,finish,sha
from risk import fit,save


def demo(inputs, scores, work):
    work.mkdir()
    folder=inputs/"PHerc0009B"
    score=scores/"PHerc0009B-native_state.npy"
    masks=[np.load(folder/(k+".npy"),allow_pickle=False) for k in ("inklabels","supervision","validation")]
    m=fit(np.load(score,allow_pickle=False),*masks)
    path=work/"risk.json"
    save(path,m)
    job=work/"local"
    controls=[]
    for policy in ("positive","margin","risk"):
        boxes=prepare(folder,score,path,work/policy if policy!="risk" else job,policy=policy)
        assert len(boxes)==8 and all(not masks[2][b.roi].any() for b in boxes)
    original=sha(job/"bank.sqlite")
    baseline=tifffile.imread(job/"edit.tif")
    allowed=tifffile.imread(job/"allowed.tif")>0
    assert (allowed&(masks[2]>0)).sum()==0
    assert int(allowed.sum())==8*128**2
    for name in ("unchanged","off_grid","invalid_level"):
        a=baseline.copy()
        if name=="off_grid":a[~allowed]=np.where(a[~allowed]>0,0,127)
        if name=="invalid_level":a[allowed]=128
        tifffile.imwrite(job/"edit.tif",a)
        try:
            finish(folder,job,work/"invalid")
        except ValueError as exc:
            controls.append([name,str(exc)])
        else:raise AssertionError(name)
        assert not (work/"invalid").exists() and original==sha(job/"bank.sqlite")
    changes=baseline.copy()
    for b in boxes:
        local=changes[b.roi]
        idx=np.flatnonzero(local>0)[0]
        local.flat[idx]=127 if local.flat[idx]==255 else 255
    tifffile.imwrite(job/"edit.tif",changes)
    counts=finish(folder,job,work/"new")
    assert counts["changed_ink"]==8 and counts["changed_inside_validation"]==0
    assert sha(job/"bank.sqlite")==original
    t=work/"new/segments/tile"
    after=tifffile.imread(t/"tile_inklabels.tif")
    assert np.array_equal(after!=masks[0],baseline!=changes)
    assert np.array_equal(tifffile.imread(t/"tile_validation_mask.tif"),masks[2])
    report=dict(counts=counts,negative_controls=controls,regions=8,changed_windows=8,source_untouched=True)
    save(work/"job-check.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","scores","work"):p.add_argument(k,type=Path)
    demo(**vars(p.parse_args()))
