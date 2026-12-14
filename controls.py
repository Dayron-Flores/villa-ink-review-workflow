"""Simple controls for the same seven fixed score maps. Reused crops, no fitting."""
import argparse
import json
from pathlib import Path
import numpy as np


def blocks(x):
    return x.reshape(8,128,8,128).transpose(0,2,1,3).reshape(64,-1)


def measure(inputs, first, extra, out):
    cases=json.loads(Path(__file__).with_name("queue").joinpath("results.json").read_text())["cases"]
    payload={}
    for name,c in cases.items():
        new="-" in name
        inp=extra/"inputs"/name if new else inputs/name
        f=extra/"scores"/(name+".npy") if new else first/"training/scores"/(name+"-native_state.npy")
        p=blocks(np.load(f,allow_pickle=False)).astype(float)/255
        valid=blocks(np.load(inp/"supervision.npy",allow_pickle=False))>0
        fields={"density":p,"positive":(p>=.5).astype(float),"variance":p*(1-p)}
        selections={}
        for k,raster in fields.items():
            for flag in (False,True):
                priority=(raster*valid if flag else raster).sum(1)
                selections[k+("_supported" if flag else "")]=np.argsort(-priority,kind="stable")[:8]
        y=blocks(np.load(inp/"inklabels.npy",allow_pickle=False))>0
        error=((y!=(p>=.5))&valid).sum(1)
        assert int(error.sum())==c["total_errors"]
        payload[name]={k:dict(indices=idx.tolist(),errors=int(error[idx].sum()),
                              support=int(valid[idx].sum())) for k,idx in selections.items()}
    for k in next(iter(payload.values())):
        base="risk_supported" if k.endswith("_supported") else "risk"
        vals=[c[k]["errors"] for c in payload.values()]
        wins=sum(int(payload[n][k]["errors"]<c["outcomes"][base]["errors"]) for n,c in cases.items())
        print(k,sum(vals[:2]),sum(vals[2:]),sum(vals),"wins for risk",wins)
    with out.open("x") as f:json.dump(payload,f,indent=2,allow_nan=False)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","first","extra","out"):p.add_argument(k,type=Path)
    measure(**vars(p.parse_args()))
