"""Evaluate the two reversible options. Recompute metrics from actual TIFF exports."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
import tifffile
from locked import table, convert


def run(inputs, first, extra, out):
    source=json.loads((first/"training/replay/model.json").read_text())
    methods={k:table(source,k) for k in ("beta","isotonic")}
    original=("PHerc0500P2","PHerc0841")
    other=("PHerc0841-A","PHerc0841-B","PHerc0500P2-A","PHerc0500P2-B","PHerc0500P2-C")
    cases={}
    for name in original+other:
        data=inputs/name if name in original else extra/"inputs"/name
        src=(first/"training/scores"/(name+"-native_state.npy") if name in original else
             extra/"scores"/(name+".npy"))
        raw=np.load(src,allow_pickle=False)
        use=np.load(data/"supervision.npy",allow_pickle=False)>0
        y=np.load(data/"inklabels.npy",allow_pickle=False)[use]>0
        p=raw[use].astype("f")/255
        row=dict(n=int(use.sum()),pixels=raw.size,ap=float(average_precision_score(y,p)),
                 raw=float(np.mean((p.astype(float)-y)**2)))
        for key,t in methods.items():
            base=np.array(source["models"][key]["table"],dtype="f")[raw[use]]
            with tempfile.TemporaryDirectory() as d:
                dst=Path(d)/"locked.tif"
                orig=Path(d)/"restored.tif"
                convert(src,dst,t,False,121)
                convert(dst,orig,t,True,107)
                calibrated=tifffile.imread(dst)
                rec=tifffile.imread(orig)
            assert np.array_equal(calibrated,t[raw])
            AP=float(average_precision_score(y,calibrated[use]))
            assert AP==row["ap"]
            row[key]=dict(before=float(np.mean((base.astype(float)-y)**2)),
                before_flips=int(((base>=.5)!=(p>=.5)).sum()),
                after=float(np.mean((calibrated[use].astype(float)-y)**2)),
                restored_errors=int((rec!=raw).sum()),
                flips=int(((calibrated>=.5)!=(raw>=128)).sum()),ap=AP)
            assert not row[key]["flips"] and not row[key]["restored_errors"]
        cases[name]=row
        print(name,*[round(x,6) for x in (row["raw"],row["beta"]["after"],row["isotonic"]["after"])])
    with out.open("x") as f:
        json.dump(cases,f,indent=2,allow_nan=False)
    for group in (original,other,original+other):
        print(len(group),sum(cases[n]["n"] for n in group),
              np.mean([cases[n]["raw"] for n in group]),
              *[(k,np.mean([cases[n][k]["after"] for n in group]),
              sum(cases[n][k]["before_flips"] for n in group)) for k in methods])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","first","extra","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
