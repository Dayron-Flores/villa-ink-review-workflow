"""Content-addressed updates for one registered Reader v3 surface, in a private local cache."""
from pathlib import Path
import hashlib, json, os, tempfile, argparse
import numpy as np
from inference.ink import recipe,combine_band,publish
from inference.predict import tile_recipe,READER


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def key(tile,signature):
    if tile.shape!=(17,384,384) or tile.dtype!=np.uint8:
        raise ValueError("Unexpected patch")
    return hashlib.sha256((signature+":"+sha(tile)).encode()).hexdigest()


def read(cache,tag):
    folder=cache/tag
    if not folder.exists():return None
    a=np.load(folder/"prediction.npy",allow_pickle=False)
    if a.shape!=(384,384) or a.dtype!=np.float32 or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError("Bad cached prediction")
    if (folder/"checksum.txt").read_text()!=tag+" "+sha(a):
        raise ValueError("Bad cached prediction digest")
    return a


def engine(checkpoint):
    import torch
    from vesuvius.ink_detection.inference import infer
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=READER:
        raise ValueError("Unexpected Reader checkpoint")
    torch.set_num_threads(4)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    model=infer.configure_single_model(checkpoint,amp_dtype="auto")
    if model.preprocessing!="tifxyz_robust":raise ValueError("Unexpected preprocessing")
    net=model.model.model.cpu().float().eval()
    @torch.inference_mode()
    def apply(a):
        tile=infer.normalize_flat_patch(a.copy(),model.preprocessing)
        data=torch.as_tensor(tile,dtype=torch.float32)[None,None]
        return net(data)["ink"][0,0].float().sigmoid().numpy()
    signature=json.dumps([READER,"f182f60:reader-cpu:robust:24:v1",torch.__version__,np.__version__,
                           torch.backends.cpu.get_cpu_capability(),torch.get_num_threads()])
    return apply,signature


def render(volume,apply,signature,cache,out,start=4):
    if volume.dtype!=np.uint8 or volume.shape!=(24,1024,1024) or not 0<=start<=7:
        raise ValueError("Expected registered 24x1024x1024 bytes and a valid depth")
    if cache is not None:cache.mkdir(parents=True,exist_ok=True)
    stats=dict(inferred=0,hits=0)
    with publish(out) as staged:
        spec=tile_recipe((start,))
        for entry in spec["sources"][0]["tiles"]:
            y,x=entry["offset"]
            patch=volume[start:start+17,y:y+384,x:x+384]
            tag=key(patch,signature)
            pred=read(cache,tag) if cache else None
            if pred is None:
                pred=apply(patch)
                if pred.shape!=(384,384) or pred.dtype!=np.float32 or not np.isfinite(pred).all():
                    raise ValueError("Invalid prediction")
                if cache:
                    with publish(cache/tag) as new:
                        np.save(new/"prediction.npy",pred,allow_pickle=False)
                        (new/"checksum.txt").write_text(tag+" "+sha(pred))
                stats["inferred"]+=1
            else:
                stats["hits"]+=1
            np.save(staged/entry["path"],pred,allow_pickle=False)
        path=staged/"recipe.json"
        path.write_text(json.dumps(spec))
        shape,sources,quorum,fade=recipe(path)
        a=combine_band(shape,sources,quorum,fade,0,shape[0])[0]
        np.save(staged/"map.npy",a,allow_pickle=False)
        stats["digest"]=sha(a)
        (staged/"counts.json").write_text(json.dumps(stats))
        del sources
    return a,stats


def shifted(a,box):
    # Simulate one normal step in a region. This is a sensitivity test, not a reconstruction.
    y,x,h,w=box
    b=a.copy()
    b[:-1,y:y+h,x:x+w]=a[1:,y:y+h,x:x+w]
    return b


def check(inputs,extra,independent,checkpoint,out):
    out.mkdir(parents=True)
    fn,sig=engine(checkpoint)
    report={}
    for name in ("PHerc0500P2","PHerc0841","PHerc0500P2-A","PHerc0500P2-B","PHerc0500P2-C",
                 "PHerc0841-A","PHerc0841-B","PHerc0814"):
        source=independent/"inputs" if name=="PHerc0814" else extra/"inputs" if "-" in name else inputs
        v=np.load(source/name/"pooled.npy",allow_pickle=False)
        with tempfile.TemporaryDirectory(dir=out) as d:
            root=Path(d)
            initial,counts=render(v,fn,sig,root/"cache",root/"first")
            cases={}
            for tag,b in (("center",(454,459,96,96)),("seam",(308,311,96,96))):
                edited=shifted(v,b)
                # Independent initial cache for each scenario, each starts from the same input.
                local= root/("cache-"+tag)
                import shutil
                shutil.copytree(root/"cache",local)
                updated,inc=render(edited,fn,sig,local,root/(tag+"-update"))
                full,control=render(edited,fn,sig,None,root/(tag+"-full"))
                y,x,h,w=b
                stale=initial.copy()
                stale[y:y+h,x:x+w]=full[y:y+h,x:x+w]
                assert np.array_equal(updated,full)
                cases[tag]=dict(original=counts,update=inc,full=control,
                    changed_voxels=int((edited[4:21]!=v[4:21]).sum()),
                    missed_when_pasting_roi=int((stale!=full).sum()),
                    missed_classes=int(((stale>=.5)!=(full>=.5)).sum()),
                    unequal=int((updated!=full).sum()),box=b)
            report[name]=cases
            print(name,[r["update"]["inferred"] for r in cases.values()],flush=True)
    with (out/"incremental.json").open("x") as f:json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="action",required=True)
    for name,keys in (("check",("inputs","extra","independent","checkpoint","out")),
                      ("update",("volume","checkpoint","cache","out"))):
        command=cmd.add_parser(name)
        for k in keys:command.add_argument(k,type=Path)
    a=p.parse_args()
    if a.action=="check":check(a.inputs,a.extra,a.independent,a.checkpoint,a.out)
    else:
        f,s=engine(a.checkpoint)
        _,stats=render(np.load(a.volume,allow_pickle=False),f,s,a.cache,a.out)
        print(stats)
