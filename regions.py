"""Spatial replication on five new, non-overlapping regions from the two target scrolls."""
from pathlib import Path
import argparse,sys,hashlib,concurrent.futures,os,json
import numpy as np
import requests

CASES={"PHerc0841-A":(21,19),"PHerc0841-B":(3,24),"PHerc0500P2-A":(34,9),
       "PHerc0500P2-B":(24,16),"PHerc0500P2-C":(34,0)}
SOURCE="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LIMIT=640*1024**2


def prepare(kit, cache, out, fetch):
    import zarr
    spec=json.loads((kit/"replay/inputs/inputs.json").read_bytes())
    # The label shards must already be present in the mirror of the original three-crop experiment.
    recorded={}
    plan={}
    for name,(i,j) in CASES.items():
        case=name.split("-")[0]
        sp=spec[case]
        y,x=sp["origin_yx_l2"]
        assert abs(i-y//128)>8 or abs(j-x//128)>8
        for other,(yy,xx) in CASES.items():
            if other!=name and other.split("-")[0]==case:
                assert abs(i-yy)>8 or abs(j-xx)>8
        for r in range(i,i+8):
            for c in range(j,j+8):
                plan[sp["source"]+f"2/0/{r}/{c}"]=sp["source_depth"]*128*128
    need=sum(n for k,n in plan.items() if not (cache/"raw"/k).is_file() and not (out/"chunks"/k).is_file())
    if need>LIMIT:raise ValueError("Exceeded planned transfer cap")
    print("CT bytes requested",need,flush=True)
    def request(item):
        k,n=item
        assert k.startswith(("PHerc0500P2/","PHerc0841/")) and ".." not in k
        existing=cache/"raw"/k
        p=existing if existing.exists() else out/"chunks"/k
        if not p.is_file():
            if not fetch:raise FileNotFoundError(k)
            with requests.get(SOURCE+k,timeout=55,stream=True) as resp:
                resp.raise_for_status()
                if int(resp.headers["Content-Length"])!=n:raise ValueError(k)
                b=resp.content
                if len(b)!=n:raise ValueError(k)
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(b)
        if p.stat().st_size!=n:raise ValueError(k)
        return k,p
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        files=dict(pool.map(request,plan.items()))
    for name,(i,j) in CASES.items():
        sp=spec[name.split("-")[0]]
        dest=out/"inputs"/name
        dest.mkdir(exist_ok=True,parents=True)
        a,b=sp["source_z_half_open"]
        stack=np.empty((24,1024,1024),np.uint8)
        for r in range(8):
            for c in range(8):
                file=files[sp["source"]+f"2/0/{r+i}/{c+j}"]
                v=np.fromfile(file,np.uint8).reshape((-1,128,128))
                stack[:,128*r:128*(r+1),128*c:128*(c+1)]=np.rint(v[a:b].reshape(24,4,128,128).mean(1))
        values={"pooled":stack}
        for key,t in [("supervision",16),("inklabels",8),("validation",1)]:
            p=cache/"raw"/sp["label_root"]/(key+".zarr")
            assert (p/"0/c/0/0").exists()
            v=zarr.open_array(str(p/"0"),mode="r")[i*512:(i+8)*512,j*512:(j+8)*512]
            grid=(v>0).reshape(1024,4,1024,4).sum((1,3))
            values[key]=np.uint8(grid>=t)*255
        recorded[name]={}
        for key,value in values.items():
            np.save(dest/(key+".npy"),value,allow_pickle=False)
            recorded[name][key]=hashlib.sha256(value.tobytes()).hexdigest()
        print("Prepared",name,flush=True)
    (out/"hashes.json").write_text(json.dumps(recorded,indent=2)+"\n")


def predictions(reader,out):
    import torch,tifffile,tempfile
    from vc_reader.reader import ZarrWriter
    from vesuvius.ink_detection.inference import infer
    from inference import predict
    assert hashlib.sha256(reader.read_bytes()).hexdigest()==predict.READER
    scores=out/"scores"
    scores.mkdir(exist_ok=True)
    torch.manual_seed(427)
    obj=infer.configure_single_model(reader,amp_dtype="auto")
    obj.model.cuda().eval()
    for name in CASES:
        if (scores/(name+".npy")).exists():continue
        ct=np.load(out/"inputs"/name/"pooled.npy",allow_pickle=False)
        with tempfile.TemporaryDirectory() as d:
            store=Path(d)/"input.zarr"
            writer=ZarrWriter.create(store,shape=ct.shape,chunks=(24,128,128),dtype="u1")
            writer[:]=ct
            del writer
            target=Path(d)/"native.tif"
            opt=infer.normalize_inference_paths(infer.parse_args([str(store),str(reader),str(target),
                "--workers","0","--batch-size","3","--device","cuda","--no-compile"]))
            infer.infer_single_zarr(args=opt,input_zarr=store,configured_model=obj,
                                    device=torch.device("cuda"),output_tiff=target)
            tile=tifffile.imread(target)
            np.save(scores/(name+".npy"),tile,allow_pickle=False)
        print("Flat CLI",name,flush=True)
    del obj
    pending=tuple(k for k in CASES if not (out/"tiles"/k/"recipe.json").is_file())
    if pending:predict.run(out/"inputs",reader,out/"tiles",cases=pending)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Checks required")
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("kit","cache","out","reader"):p.add_argument(key,type=Path)
    p.add_argument("--fetch",action="store_true")
    args=p.parse_args()
    prepare(args.kit,args.cache,args.out,args.fetch)
    assert json.loads((args.out/"hashes.json").read_text())==json.loads(Path(__file__).with_name("region-inputs.json").read_text())
    predictions(args.reader,args.out)
