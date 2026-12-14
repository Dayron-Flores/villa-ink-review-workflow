"""Apply a bounded operation to an aligned crop without overwriting existing files."""
from pathlib import Path
import argparse, csv, json
import numpy as np
from extensions import choose,counts,curves,draw,strata,edge_weights,ensemble,fuse_valid,reorder
from locked import table
from transfer import array


def boolmask(path):
    a=array(path)
    if not np.isin(a,(0,1,255)).all():raise ValueError("Expected 0 and 1 or 255")
    return a>0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="action",required=True)
    for name,args in [("sample",("score","valid")),("rank",("score","second","editable")),
                      ("edges",("ink","valid")),("combine",("score","restored")),
                      ("apply",("score","gate")),("fusion",("model","score","ct","observed")),
                      ("fit",("score","ink","train","validation","model"))]:
        p=cmd.add_parser(name)
        for k in (*args,"output"):p.add_argument(k,type=Path)
        if name=="edges":p.add_argument("--box",type=int,nargs=4,required=True,metavar=("Y","X","H","W"))
        if name=="sample":
            p.add_argument("--budget",type=int,required=True)
            p.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    action=args.action
    if action!="edges":score=array(args.score)
    if action=="fit":
        ink=boolmask(args.ink)
        train=boolmask(args.train)
        val=boolmask(args.validation)
        if (train&val).any():raise ValueError("Overlapping train/validation")
        stats=sum(counts(score[i:i+128],ink[i:i+128],train[i:i+128]) for i in range(0,len(score),128))
        iso,temp=curves(stats)
        beta=table(json.loads(args.model.read_text()))
        constrained=table({"models":{"isotonic":{"table":iso}}},"isotonic")
        fitted=choose({"temperature":temp,"locked_beta":beta,"locked_iso":constrained},
                      counts(score,ink,val))
        with args.output.open("x") as f:json.dump(fitted,f,indent=2,allow_nan=False)
        return
    if action=="apply":
        t=np.asarray(json.loads(args.gate.read_text())["table"],"f4")
        if (score.dtype!=np.uint8 or score.ndim!=2 or t.shape!=(256,) or not np.isfinite(t).all()
            or t.min()<0 or t.max()>1 or (np.diff(t)<=0).any() or np.any((t>=.5)!=(np.arange(256)>=128))):
            raise ValueError("Bad gate or invalid byte scores")
        a=t[score]
    if action=="sample":
        indices,w=draw(strata(score,boolmask(args.valid)),args.budget,args.seed)
        with args.output.open("x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["y","x","weight"])
            for i,v in zip(indices,w,strict=True):
                writer.writerow([*divmod(int(i),score.shape[1]),float(v)])
        return
    if action=="edges":a=edge_weights(boolmask(args.ink),boolmask(args.valid),args.box)
    if action=="rank":a=reorder(score,array(args.second),boolmask(args.editable))
    if action=="combine":a=ensemble(score,array(args.restored))
    if action=="fusion":a=fuse_valid(json.loads(args.model.read_text()),score,array(args.ct),boolmask(args.observed))
    with args.output.open("xb") as f:np.save(f,a,allow_pickle=False)


if __name__=="__main__":
    main()
