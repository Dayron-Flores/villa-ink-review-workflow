"""Build a local annotation job or convert its edited TIFF into a new Villa segment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
import tifffile
from inference.ink import publish, read
from bridge.roundtrip import read_source, bind, export

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"queue"))
from risk import estimate, select, windows
from example_bank import Box, Bank, create

LEVELS=np.array([0,127,255],dtype=np.uint8)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(crop, score, model, job, *, budget=8, side=128, policy="risk"):
    ct, ink, sup, val=read_source(crop)
    raw=read(score)
    if raw.shape!=ink.shape or raw.dtype!=np.uint8:
        raise ValueError("Expected a registered byte score")
    if policy=="risk":
        if model is None:raise ValueError("Supply the source risk model")
        field=estimate(json.loads(model.read_bytes()),raw)
    elif policy=="positive":
        field=(raw>=128).astype(float)
    elif policy=="margin":
        field=.5-np.abs(raw.astype(float)/255-.5)
    else:
        raise ValueError("Unknown ranking policy")
    valid=sup>0
    blocked=windows(val>0,side).any(axis=1)
    if not 1<=budget<=int((~blocked).sum()):
        raise ValueError("Insufficient full windows outside validation")
    field=field*valid
    priority=windows(field,side).sum(1)
    indices=np.argsort(-np.where(blocked,-1,priority),kind="stable")[:budget]
    if np.any(windows(valid,side)[indices].sum(1)==0):
        raise ValueError("Budget includes empty supervision. Reduce budget")
    boxes=[]
    active=np.zeros_like(val)
    for k in indices:
        r,c=divmod(int(k),raw.shape[1]//side)
        b=Box(r*side,c*side,side,side)
        boxes.append(b)
        active[b.roi]=255
    ternary=LEVELS[np.where(valid,1+(ink>0),0)]
    with publish(job) as d:
        create(d/"bank.sqlite",ct,boxes,ink>0,valid,role="review")
        bind(crop,d/"bank.sqlite",d/"anchor.json")
        with (d/"regions.csv").open("x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["rank","y0","x0","y1","x1","policy","priority"])
            for i,(b,k) in enumerate(zip(boxes,indices,strict=True)):
                writer.writerow([i+1,b.y,b.x,b.y+b.h,b.x+b.w,policy,float(priority[k])])
        for name,a in (("edit",ternary),("allowed",active),("reader",raw),("ct",ct)):
            tifffile.imwrite(d/(name+".tif"),a,photometric="minisblack",metadata=None)
        files={k:sha(d/k) for k in ("bank.sqlite","anchor.json","regions.csv","allowed.tif","reader.tif","ct.tif")}
        (d/"job.json").write_text(json.dumps(files,indent=2))
    return boxes


def finish(crop, job, output):
    # Rebuild from the immutable baseline on every run. Only edit.tif may change.
    files=json.loads((job/"job.json").read_bytes())
    for name in ("bank.sqlite","anchor.json","regions.csv","allowed.tif","reader.tif","ct.tif"):
        if sha(job/name)!=files[name]:
            raise ValueError("The fixed job inputs have changed")
    _,ink,sup,val=read_source(crop)
    old=np.where(sup>0,1+(ink>0),0).astype("u1")
    a=read(job/"edit.tif")
    if a.shape!=old.shape or a.dtype!=np.uint8 or not np.isin(a,LEVELS).all():
        raise ValueError("Use a registered uint8 0/127/255 image")
    new=np.searchsorted(LEVELS,a).astype("u1")
    changed=old!=new
    if np.any(changed & ((val>0)|(read(job/"allowed.tif")==0))):
        raise ValueError("Change outside the review region")
    if not changed.any():raise ValueError("No edits")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"working.sqlite"
        shutil.copyfile(job/"bank.sqlite",path)
        bank=Bank(path)
        tally=0
        for b in bank.boxes:
            delta=int(changed[b.roi].sum())
            if delta:
                _,rev=bank.snapshot(b)
                bank.revise(b,old[b.roi],new[b.roi],revision=rev)
                tally+=delta
        if tally!=int(changed.sum()):raise ValueError("Review boxes do not match changes")
        return export(crop,path,job/"anchor.json",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="action",required=True)
    pack=cmd.add_parser("prepare")
    for k in ("crop","score","job"):pack.add_argument(k,type=Path)
    pack.add_argument("--model",type=Path)
    pack.add_argument("--policy",choices=["risk","positive","margin"],default="risk")
    pack.add_argument("--budget",type=int,default=8)
    pack.add_argument("--side",type=int,default=128)
    submit=cmd.add_parser("finish")
    for k in ("crop","job","output"):submit.add_argument(k,type=Path)
    kwargs=vars(parser.parse_args())
    fn=prepare if kwargs.pop("action")=="prepare" else finish
    print(fn(**kwargs))
