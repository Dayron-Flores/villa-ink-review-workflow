"""Reproduce the source-only transfer experiment on three public crops."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from transfer import array, source, predict, ALL, HALO, match_histogram

CASES = ("PHerc0009B","PHerc0500P2","PHerc0841")


def checksum(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()


def measure(target, p):
    if not np.all(np.isfinite(p)) or p.max()>1 or p.min()<0:
        raise ValueError("Invalid prediction")
    pos = p>=0.5
    tp = int((pos & target).sum())
    fp = int((pos & ~target).sum())
    n, ink = len(p), int(target.sum())
    return dict(n=n, ink=ink, brier=float(np.mean((p.astype(float)-target)**2)),
                ap=float(average_precision_score(target,p)),tp=tp, fp=fp,
                recall=tp/ink,precision=tp/max(tp+fp,1),fpr=fp/(n-ink),f1=2*tp/(ink+tp+fp))


def replay(inputs, scores, kit, dest):
    dest.mkdir(parents=True)
    spec=json.loads((kit/"replay/inputs/inputs.json").read_bytes())
    refs=json.loads((kit/"evidence/json/after-infer.json").read_bytes())["cases"]
    def load(case):
        def read(n,key):
            a=array(inputs/case/(n+".npy"))
            if checksum(a)!=spec[case]["checksums"][key]:
                raise ValueError((case,n))
            return a
        ct=read("pooled","stack.npy")
        ink,s,v=[read(n,"labels/"+n+".png")>0 for n in ("inklabels","supervision","validation")]
        sc=array(scores/(case+"-native_state.npy"))
        if checksum(sc)!=refs[case]["outputs"]["native_state"]:
            raise ValueError("Check CLI revision and CUDA environment for "+case)
        return sc,ct,ink,s,v
    name=CASES[0]
    score,*_=load(name)
    m=source(inputs/name,score)
    # Freeze all choices before opening either target.
    (dest/"model.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    m=json.loads((dest/"model.json").read_text())
    names=ALL+("selected","mix")
    rows=[]
    checks={}
    for case in CASES[1:]:
        score,ct,ink,mask,v=load(case)
        assert v[mask].all()
        def render(block):
            sink={k:np.empty(score.shape,np.float32) for k in names}
            predict(m,score,ct,names,block,sink)
            return sink
        whole=render(len(score))
        streamed=render(128)
        errors={n:float(np.max(np.abs(whole[n]-streamed[n]))) for n in names}
        assert max(errors.values()) < 2e-6
        checks[case]={"max_abs_error_by_head":errors,"max_slab_rows":128+2*HALO,
                      "full_rows":len(score),"selected_hash":checksum(streamed["selected"])}
        for name in names:
            p=streamed[name]
            met=measure(ink[mask],p[mask])
            rim=mask & (np.abs(p-.5)<.05)
            rows.append(dict(case=case,head=name,**met,near_boundary=int(rim.sum())))
        ranked=match_histogram(score,streamed["spatial"])
        assert np.array_equal(np.bincount(ranked.ravel(),minlength=256),np.bincount(score.ravel(),minlength=256))
        p=ranked.astype(np.float32)/255
        rows.append(dict(case=case,head="preserve",**measure(ink[mask],p[mask]),
                         near_boundary=int(np.sum(mask & (np.abs(p-.5)<.05)))))
        checks[case]["histogram"]=dict(changed_bins=0,support=int((score>=128).sum()),
            relocated_to_positive=int(np.sum((score<128)&(ranked>=128))))
        for k in ("raw","beta","isotonic","spatial","ct","selected"):
            one=np.empty_like(whole[k])
            predict(m,None if k=="ct" else score, ct if k=="ct" or k=="selected" else None,[k],213,{k:one})
            assert np.allclose(one,whole[k],atol=2e-6,rtol=0)
        print(case, "complete",flush=True)
    with (dest/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    means={k:{field:float(np.mean([row[field] for row in rows if row["head"]==k]))
              for field in ("brier","ap","precision","recall","f1","fpr")} for k in names+("preserve",)}
    report={k:v for k,v in m.items() if k!="models"}
    report.update(target_means=means,streaming=checks)
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,r in means.items():print(k,*[round(v,5) for v in r.values()])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Enable checks")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","scores","kit","dest"):p.add_argument(k,type=Path)
    a=p.parse_args()
    replay(**vars(a))
