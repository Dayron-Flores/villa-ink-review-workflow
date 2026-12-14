"""Evaluate the existing score-only review queue on another scroll. No refit on the target."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from inference.ink import recipe,combine_band
sys.path.insert(0,str(Path(__file__).parent/"queue"))
from risk import fit,estimate,windows,select


def run(inputs,original,independent,out):
    src=inputs/"PHerc0009B"
    arrays=[np.load(src/(k+".npy"),allow_pickle=False) for k in ("inklabels","supervision","validation")]
    m=fit(np.load(original/"training/scores/PHerc0009B-native_state.npy",allow_pickle=False),*arrays)
    crop=independent/"inputs/PHerc0814"
    raw=np.load(independent/"scores/PHerc0814.npy",allow_pickle=False)
    support=np.load(crop/"supervision.npy",allow_pickle=False)>0
    shape,models,quorum,fade=recipe(independent/"tiles/PHerc0814/recipe.json")
    depth=combine_band(shape,models,quorum,fade,0,len(raw))[2]
    p=raw.astype(float)/255
    methods={"risk":estimate(m,raw),"positive":1.*(raw>=128),"density":p,
             "margin":.5-np.abs(p-.5),"depth":depth,"variance":p*(1-p)}
    chosen={"coverage":select(support)}
    for k,v in methods.items():
        chosen[k]=select(v)
        chosen[k+"_supported"]=select(v*support)
    ink=np.load(crop/"inklabels.npy",allow_pickle=False)>0
    err=windows((ink!=(raw>=128))&support).sum(1)
    n=windows(support).sum(1)
    report=dict(case="PHerc0814",errors=err.tolist(),n=n.tolist(),random=float(err.sum()/8),
        rankings={k:dict(windows=i.tolist(),disagreements=int(err[i].sum()),annotated=int(n[i].sum())) for k,i in chosen.items()})
    with out.open("x") as f:json.dump(report,f,indent=2)
    print({k:v["disagreements"] for k,v in report["rankings"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","original","independent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
