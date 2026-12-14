"""Audit ten independent operations and run a reserved-crop check."""
from pathlib import Path
import argparse, csv, json, hashlib
import numpy as np
from scipy import ndimage as nd
from sklearn.metrics import average_precision_score
from transfer import predict, match_histogram, HALO
from locked import table,restore
from extensions import (counts,curves,choose,reorder,fuse_valid,strata,draw,edge_weights,
                        rim,protect_center,ensemble)


def save(path,d):
    with path.open("x") as f:json.dump(d,f,indent=2,allow_nan=False)


def load(path):
    return np.load(path,mmap_mode="r",allow_pickle=False)


def item(method,condition,reference,**measurement):
    return dict(method=method,condition=condition,reference=reference,measurement=measurement,cases={})


def prepare(inputs,original,out):
    src=inputs/"PHerc0009B"
    score=load(original/"training/scores/PHerc0009B-native_state.npy")
    ink,valid,test=[load(src/(k+".npy"))>0 for k in ("inklabels","supervision","validation")]
    eligible=valid&~nd.maximum_filter(test,129)
    eligible_idx=np.flatnonzero(eligible)
    model=json.loads((original/"training/replay/model.json").read_bytes())
    # Match the exact subset used for fitting the original ungrouped isotonic curve.
    train=np.zeros_like(valid)
    train.ravel()[np.random.default_rng(model["seed"]).permutation(eligible_idx)[:model["train_budget"]]]=True
    shards=[counts(score[i:i+97],ink[i:i+97],train[i:i+97]) for i in range(0,len(ink),97)]
    stats=sum(shards)
    assert np.array_equal(stats,counts(score,ink,train)) and not (train&test).any()
    assert np.array_equal(sum(reversed(shards)),stats)
    iso,temp=curves(stats)
    delta=float(np.max(abs(iso-np.array(model["models"]["isotonic"]["table"]))))
    assert delta<1e-12
    cal={"temperature":temp,"locked_beta":table(model),"locked_iso":table(model,"isotonic")}
    for k in ("beta","isotonic"):
        cal[k]=np.asarray(model["models"][k]["table"],dtype="f4")
    selected=choose(cal,counts(score,ink,test&valid))
    free=min(model["validation"],key=lambda k:model["validation"][k]["brier"])
    assert free=="isotonic" and model["chosen"]=="beta"
    sm={k:v.tolist() for k,v in cal.items()}
    save(out/"calibration.json",dict(curves=sm,gate=selected))
    experiment={
      "T01":item("Boundary-preserving beta LUT","Fixed 0.5 cutoff for byte Reader scores",
                 "Raw probability and source temperature fit"),
      "T02":item("Merge score-count vectors before fitting isotonic calibration",
                 "Integer byte scores and two annotated classes","Pointwise isotonic regression",
                 shards=len(shards),count_bytes=stats.nbytes,sample_bytes=int(train.sum())*2,
                 samples=int(stats[0].sum()),used_byte_values=int((stats[0]>0).sum()),
                 max_abs_fit_difference=delta,order_independent=True),
      "T03":item("96-pixel reflected input context, replace only the 64-pixel rim",
                 "Prepared crops with incomplete context at the edges","Native flat CLI and padding everywhere"),
      "T04":item("Masked rank transport","Reorder within a fixed editable footprint, keep histogram",
                 "Whole-map histogram transfer using the same paired predictor"),
      "T05":item("Propagate missing CT support over fusion dependencies",
                 "Known 24-plane validity, score map independently available","Mask only the missing XY footprint"),
      "T06":item("Stratified sampling with inverse probability weights",
                 "Estimate supervised ink prevalence under a fixed label budget, simulated",
                 "Equal-budget uniform samples without replacement",seeds=100,budgets=[256,1024,4096]),
      "T07":item("Three-pixel label halo for a 7 by 7 boundary loss",
                 "Observed labels only, validate against a full-raster oracle","Weights computed on separate patches"),
      "T08":item("Reject unsafe tables on the entire 256-level domain before selection",
                 "Preserve the deployed operating point plus rank order","Prior source AP gate and minimum source loss",
                 selected=selected["selected"],rejected=selected["rejected"],source_brier=selected["validation_brier"],
                 prior_gate=model["chosen"],loss_only=free),
      "T09":item("Average native and restored transposed maps",
                 "XY transpose consistency, square resolution, two score maps",
                 "Single pass, Villa mirror ensemble and both mirror ensembles"),
      "T10":item("Finite-context streaming in nondividing strips","Bound simultaneous dense features",
                 "Whole-image application of all score and CT heads",halo=HALO,strip_rows=[73,191])
    }
    groups=strata(score,eligible)
    true=float(ink[eligible].mean())
    frame={}
    for budget in experiment["T06"]["measurement"]["budgets"]:
        uniform=[]; stratified=[]
        for seed in range(100):
            idx,w=draw(groups,budget,seed)
            assert len(np.unique(idx))==budget and np.isclose(w.sum(),1) and eligible.ravel()[idx].all()
            stratified.append(float(ink.ravel()[idx]@w))
            ctrl=np.random.default_rng(seed).choice(eligible_idx,budget,replace=False)
            uniform.append(float(ink.ravel()[ctrl].mean()))
        frame[str(budget)]=dict(truth=true,uniform=uniform,stratified=stratified,
            uniform_mae=float(np.mean(abs(np.array(uniform)-true))),
            stratified_mae=float(np.mean(abs(np.array(stratified)-true))))
    experiment["T06"]["cases"]["PHerc0009B"]=frame
    experiment["T07"]["cases"]["PHerc0009B"]=check_edges(ink,eligible)
    return experiment,model,cal,selected


def check_edges(ink,m):
    # Independent box-sum oracle. Both supervised classes required.
    from scipy.signal import convolve2d
    kernel=np.ones((7,7),dtype=np.int16)
    pos=convolve2d((ink&m).astype("i2"),kernel,mode="same",boundary="fill")
    neg=convolve2d((~ink&m).astype("i2"),kernel,mode="same",boundary="fill")
    ref=m.astype("u1")*(1+2*((pos>0)&(neg>0)))
    naive=np.empty_like(ref); protected=np.empty_like(ref)
    for y in range(0,len(m),128):
        for x in range(0,m.shape[1],128):
            b=(y,x,min(128,len(m)-y),min(128,m.shape[1]-x))
            for a,h in ((naive,0),(protected,3)):
                a[y:y+128,x:x+128]=edge_weights(ink,m,b,h)
    assert np.array_equal(protected,ref)
    return dict(baseline=int((naive!=ref).sum()),errors=int((protected!=ref).sum()),
                boundary=int((ref==3).sum()),masked_leaks=int((protected[~m]>0).sum()))


def measures(y,p):
    p=p.astype(float)
    if not len(y) or not np.isfinite(p).all():raise ValueError("Invalid metric inputs")
    positive=p>=.5
    tp=int((y&positive).sum())
    return dict(n=len(y),ink=int(y.sum()),brier=float(np.mean((y-p)**2)),
        ap=float(average_precision_score(y,p)) if y.any() and (~y).any() else None,
        f1=2*tp/max(1,int(y.sum()+positive.sum())),errors=int((y!=positive).sum()))


def deploy(model,cal,selected,folder,views):
    # No evaluation masks are opened here.
    ct=load(folder/"pooled.npy")
    sc=load(views/"raw.npy")
    outputs={}
    for k in ("raw","pad","mirror","transpose","mirror_t"):
        outputs[k]=load(views/(k+".npy"))
    for name in ("pair","eight"):
        outputs[name]=load(views/(name+".npy"))
    pair=ensemble(sc,outputs["transpose"])
    assert np.array_equal(pair,outputs["pair"])
    assert np.array_equal(outputs["eight"],ensemble(outputs["mirror"],outputs["mirror_t"]))
    # The formula commutes with transpose even on nonsquare grids.
    paired_t=ensemble(outputs["transpose"].T,sc.T).T
    changed=int((sc!=outputs["transpose"]).sum())
    diff=int((outputs["mirror"]!=outputs["mirror_t"]).sum())
    symmetry=dict(native_changed=changed,mirror_changed=diff,
                  pair_changed=int((paired_t!=pair).sum()),positions=sc.size)
    border=rim(sc.shape)
    corrected=protect_center(sc,outputs["pad"])
    edge_info=dict(full_pad_interior_changes=int((outputs["pad"][~border]!=sc[~border]).sum()),
                   protected_interior_changes=int((corrected[~border]!=sc[~border]).sum()))
    assert not edge_info["protected_interior_changes"]
    calibrated={k:v[sc] for k,v in cal.items()}
    calibrated["gate"]=np.asarray(selected["table"],"f4")[sc]
    for k in ("locked_beta","locked_iso"):
        assert np.array_equal(restore(calibrated[k],cal[k]),sc)
    flips={k:int(((v>=.5)!=(sc>=128)).sum()) for k,v in calibrated.items()}
    ranks=dict(whole=match_histogram(sc,pair),masked=reorder(sc,pair,border))
    rankinfo=dict(global_changes_outside=int((ranks["whole"][~border]!=sc[~border]).sum()),
        masked_changes_outside=int((ranks["masked"][~border]!=sc[~border]).sum()),
        changed_inside=int((ranks["masked"][border]!=sc[border]).sum()),
        changed_bins=int((np.bincount(ranks["masked"].ravel(),minlength=256)!=np.bincount(sc.ravel(),minlength=256)).sum()))
    # Bound simultaneous feature planes. Compare every output pixel for each head.
    names=tuple(model["models"])+("selected","mix")
    def compute(rows):
        dest={k:np.empty(sc.shape,"f4") for k in names}
        predict(model,sc,ct,names,rows,dest)
        return dest
    ref=compute(len(sc))
    stream={}
    for b in (73,191):
        slab=compute(b)
        stream[str(b)]=dict(maximum_input_rows=min(len(sc),b+2*HALO),height=len(sc),width=sc.shape[1],
            unequal={n:int((ref[n]!=slab[n]).sum()) for n in names})
        del slab
    # Simulated absent CT. The native Reader score is held fixed and trusted.
    valid=np.ones_like(ct,dtype=bool)
    y,x=(n//2-64 for n in sc.shape)
    valid[8:12,y:y+128,x:x+128]=False
    damaged=np.where(valid,ct,0).astype("u1")
    baseline={"fusion":np.empty_like(sc,dtype="f4")}
    predict(model,sc,damaged,["fusion"],128,baseline)
    naive=valid.all(0)
    keep=fuse_valid(model,sc,damaged,valid)
    good=np.isfinite(keep)
    clean=ref["fusion"]
    quality=dict(naive_kept=int(naive.sum()),kept=int(good.sum()),positions=sc.size,
                 naive_contaminated=int((abs(baseline["fusion"][naive]-clean[naive])>1e-6).sum()),
                 contaminated=int((abs(keep[good]-clean[good])>1e-6).sum()),
                 max_difference=float(np.max(abs(keep[good]-clean[good]))))
    maps={k:(a.astype("f4")/255 if a.dtype==np.uint8 else a) for k,a in outputs.items()}
    maps["protected"]=corrected.astype("f4")/255
    return maps,calibrated,border,dict(symmetry=symmetry,edge_info=edge_info,rankinfo=rankinfo,
                                       quality=quality,stream=stream,flips=flips)


def assess(entries,model,cal,selected,folder,views):
    name=folder.name
    maps,calibrated,border,engineering=deploy(model,cal,selected,folder,views)
    # First access to evaluation masks. No changes to the deployment maps below.
    ink=load(folder/"inklabels.npy")>0
    use=load(folder/"supervision.npy")>0
    test=load(folder/"validation.npy")>0
    def add(key,**values):
        entries[key]["cases"][name]=values
    reports={k:measures(ink[use],a[use]) for k,a in {**maps,**calibrated}.items()}
    flips=engineering["flips"]
    add("T01",raw=reports["raw"],temperature=reports["temperature"],protected=reports["locked_beta"],
        flips=flips["locked_beta"],plain_flips=flips["beta"])
    add("T02",raw=reports["raw"],plain=reports["isotonic"],protected=reports["locked_iso"],
        flips=flips["locked_iso"],plain_flips=flips["isotonic"])
    edges=use&border
    add("T03",**engineering["edge_info"],rim={k:measures(ink[edges],maps[k][edges]) if edges.any() else None
          for k in ("raw","protected")},whole={k:reports[k] for k in ("raw","protected","pad")})
    add("T04",**engineering["rankinfo"])
    add("T05",**engineering["quality"])
    # The target edge weights are a test of tiling only. No target fitting takes place.
    add("T07",**check_edges(ink,use))
    add("T08",prior_flips=flips["beta"],unconstrained_flips=flips["isotonic"],
        selected_flips=flips["gate"],raw=reports["raw"],selected=reports["gate"])
    add("T09",**engineering["symmetry"],scores={k:reports[k] for k in ("raw","transpose","pair","mirror","eight")})
    add("T10",**engineering["stream"])
    print(name,"AP native, pair, mirrors, eight",*[round(reports[k]["ap"],6) for k in ("raw","pair","mirror","eight")],
          "nonidentical by strip",[sum(s["unequal"].values()) for s in engineering["stream"].values()],flush=True)
    return dict(validation_pixels=int((test&use).sum()),supervised=int(use.sum()),
                scores={k:measures(ink[use&test],p[use&test]) for k,p in {**maps,**calibrated}.items()} if (use&test).any() else {})


def audit(inputs,original,extra,views,out,external=None):
    out.mkdir(parents=True)
    entries,model,cal,selected=prepare(inputs,original,out)
    if external is not None:
        reserved=assess(entries,model,cal,selected,external/"PHerc0814",views/"PHerc0814")
        save(out/"reserved.json",reserved)
    else:
        for name in ("PHerc0500P2","PHerc0841","PHerc0500P2-A","PHerc0500P2-B","PHerc0500P2-C","PHerc0841-A","PHerc0841-B"):
            src=extra/"inputs" if "-" in name else inputs
            path=(extra/"scores"/(name+".npy") if "-" in name else original/"training/scores"/(name+"-native_state.npy"))
            assert np.array_equal(load(path),load(views/name/"raw.npy"))
            assess(entries,model,cal,selected,src/name,views/name)
    save(out/"proof.json",entries)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","original","extra","views","out"):p.add_argument(k,type=Path)
    p.add_argument("--external",type=Path)
    audit(**vars(p.parse_args()))
