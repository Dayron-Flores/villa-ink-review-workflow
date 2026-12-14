"""Inspect fixed-head transfer and review queues over the five extra regions."""
from pathlib import Path
import tempfile, json, argparse, csv
import numpy as np
from sklearn.metrics import average_precision_score
from scipy.ndimage import maximum_filter
import tifffile
from regions import CASES
from inference.ink import fuse
from training.transfer import ALL,array,predict,match_histogram


def measure(y,p):
    pos=p>=0.5
    tp=int((y&pos).sum())
    fp=int((~y&pos).sum())
    n=int(y.sum())
    if not 0<n<len(y):raise ValueError("Both classes required")
    return dict(ap=float(average_precision_score(y,p)),brier=float(np.mean((y-p.astype(float))**2)),
        precision=tp/max(1,tp+fp),recall=tp/n,f1=2*tp/(n+tp+fp),fpr=fp/(len(y)-n))


def windows(a):
    assert a.shape==(1024,1024)
    return a.reshape(8,128,8,128).transpose(0,2,1,3).reshape(64,-1)


def queue_tests(raw,spread,mask,y):
    # Same raw target and budget for both rankings. No ink values during selection.
    q=windows(spread)
    u=windows(.5-np.abs(raw-.5))
    valid=windows(mask)
    coverage=valid.sum(1)
    results={}
    proposals={}
    for name,value in (("depth",q),("margin",u)):
        proposals[name]=value.mean(1)
        proposals[name+"_supported"]=(valid*value).mean(1)
    chosen={k:np.argsort(-v,kind="stable") for k,v in proposals.items()}
    for n in (4,8,12,16):
        costs=windows((y!=(raw>=.5))&mask).sum(1)
        table={"random":dict(errors=float(costs.sum()*n/64),support=float(coverage.sum()*n/64))}
        for name,order in chosen.items():
            idx=order[:n]
            table[name]={"errors":int(costs[idx].sum()),"support":int(coverage[idx].sum())}
        results[str(n)]=table
    return results


def case_result(folder,name,model):
    inp=folder/"inputs"/name
    score=array(folder/"scores"/(name+".npy"))
    ct=array(inp/"pooled.npy")
    with tempfile.TemporaryDirectory() as d:
        sub=Path(d)/"combined"
        fuse(folder/"tiles"/name/"recipe.json",sub,128)
        spread=tifffile.imread(sub/"disagreement.tif")
        assert np.isfinite(spread).all()
    results={k:np.empty(score.shape,np.float32) for k in ALL+("selected","mix")}
    predict(model,score,ct,list(results),128,results)
    order=match_histogram(score,results["spatial"])
    assert np.array_equal(np.bincount(order.ravel(),minlength=256),np.bincount(score.ravel(),minlength=256))
    results["preserve"]=order.astype("f")/255
    y=array(inp/"inklabels.npy")>0
    mask=array(inp/"supervision.npy")>0
    valid=array(inp/"validation.npy")>0
    return dict(n=int(mask.sum()),ink=int((y&mask).sum()),validation=int((valid&mask).sum()),
        raw_errors=int(((y!=(score>=128))&mask).sum()),
        heads={k:measure(y[mask],p[mask]) for k,p in results.items()},
        review=queue_tests(results["raw"],spread,mask,y))


def summarize(cases):
    avg={}
    for key in ("4","8","12","16"):
        avg[key]={}
        for name in ("random","depth","margin","depth_supported","margin_supported"):
            rows=[c["review"][key][name] for c in cases.values()]
            err=sum(r["errors"] for r in rows)
            support=sum(r["support"] for r in rows)
            avg[key][name]=dict(errors=err,support=support,rate=err/max(1,support))
    heads={}
    for k in ALL+("selected","mix","preserve"):
        row={}
        for m in ("ap","brier","precision","recall","f1","fpr"):
            a=np.array([v["heads"][k][m] for v in cases.values()])
            b=np.array([v["heads"]["raw"][m] for v in cases.values()])
            row[m]=float(a.mean())
            row[m+"_wins"]=int((a<b if m in ("brier","fpr") else a>b).sum())
        heads[k]=row
    return dict(queues=avg,heads=heads)


def run(folder,file,output):
    model=json.loads(file.read_text())
    assert model["chosen"]=="beta"
    cases={name:case_result(folder,name,model) for name in CASES}
    summary=summarize(cases)
    payload=dict(cases=cases,summary=summary)
    with output.open("x") as f:json.dump(payload,f,indent=2,allow_nan=False)
    for k,c in cases.items():
        print(k,c["n"],[j["errors"] for j in c["review"]["8"].values()])
    print("Combined",summary["queues"]["8"])
    for k,v in summary["heads"].items():
        print(k,*[round(v[m],5) for m in ("brier","brier_wins","ap","ap_wins","recall","f1")])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Enable checks")
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("folder","file","output"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
