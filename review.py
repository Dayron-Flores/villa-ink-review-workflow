"""Train the lightweight heads, select review windows and save their real CT in a bank."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np
from training.transfer import source, array, predict
from inference.ink import fuse, queue
sys.path.insert(0,str(Path(__file__).resolve().parent/"data"))
from example_bank import Bank, Box, create


def run(inputs,scores,tiles,out):
    out.mkdir(parents=True)
    ref="PHerc0009B"
    model=source(inputs/ref,array(scores/(ref+"-native_state.npy")))
    (out/"source.json").write_text(json.dumps(model,allow_nan=False))
    result={}
    for name in ("PHerc0500P2","PHerc0841"):
        d=out/name
        d.mkdir()
        a=array(scores/(name+"-native_state.npy"))
        heads=("raw","beta","spatial")
        dest={h:np.empty(a.shape,np.float32) for h in heads}
        predict(model,a,None,heads,128,dest)
        config=dict(shape=a.shape,quorum=3,sources=[])
        for k,raster in dest.items():
            np.save(d/(k+".npy"),raster,allow_pickle=False)
            config["sources"].append(dict(name=k,scale=1,tiles=[dict(path=k+".npy")]))
        (d/"inputs.json").write_text(json.dumps(config))
        fuse(d/"inputs.json",d/"combined",128)
        fuse(tiles/name/"recipe.json",d/"depth",128)
        result[name]={}
        for trial in ("combined","depth"):
            audit=d/trial/"audit"
            queue(d/trial/"disagreement.tif",audit,side=128,limit=8)
            with (audit/"review.csv").open() as f:
                boxes=[Box(int(r["y0"]),int(r["x0"]),128,128) for r in csv.DictReader(f)]
            assert len(boxes)==8 and len(set(boxes))==8
            # Both CT and score rasters are available before annotations are opened.
            ct=array(inputs/name/"pooled.npy")
            labels=array(inputs/name/"inklabels.npy")>0
            mask=array(inputs/name/"supervision.npy")>0
            create(audit/"review.sqlite",ct,boxes,labels,mask,role="review")
            saved=Bank(audit/"review.sqlite")
            assert saved.role=="review"
            for k,b in enumerate(boxes):
                sample=saved[k]
                assert np.array_equal(sample["image"],ct[(slice(None),*b.roi)])
                assert np.array_equal(sample["weight"],mask[b.roi])
            errors=((a>=128)!=labels)&mask
            picked=sum(int(errors[b.roi].sum()) for b in boxes)
            positions=sum(int(mask[b.roi].sum()) for b in boxes)
            result[name][trial]=dict(selected_errors=picked,selected_supervised=positions,
                total_errors=int(errors.sum()),total_supervised=int(mask.sum()),
                random_expected_errors=float(errors.sum())*len(boxes)/64,windows=len(boxes),
                selected_fraction=picked/positions,all_fraction=float(errors.sum()/mask.sum()))
    (out/"review.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Enable checks")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","scores","tiles","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
