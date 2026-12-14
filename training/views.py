"""Evaluate registered XY contexts via the exact flat Reader v3 path from Villa."""
from pathlib import Path
import argparse
import hashlib
import tempfile
import numpy as np


def canvas(ct, transpose=False, pad=0):
    if ct.ndim!=3 or ct.shape[0]!=24 or ct.dtype!=np.uint8 or min(ct.shape[1:])<384:
        raise ValueError("Expected registered 24-plane byte CT, at least 384 by 384")
    if transpose:
        ct=ct.transpose(0,2,1)
    if pad:
        ct=np.pad(ct,((0,0),(pad,pad),(pad,pad)),mode="reflect")
    return np.ascontiguousarray(ct)


def align(a, transpose=False, pad=0):
    if pad:
        a=a[pad:-pad,pad:-pad]
    return np.ascontiguousarray(a.T if transpose else a)


def predict(data, checkpoint, net, mirror=False):
    import torch,tifffile
    from vc_reader.reader import ZarrWriter
    from vesuvius.ink_detection.inference import infer
    with tempfile.TemporaryDirectory() as d:
        store=Path(d)/"input.zarr"
        writer=ZarrWriter.create(store,shape=data.shape,chunks=(24,128,128),dtype="u1")
        writer[:]=data
        del writer
        target=Path(d)/"raw.tif"
        flags=["--tta-mirror","--tta-batch-size","1"] if mirror else []
        opt=infer.normalize_inference_paths(infer.parse_args([str(store),str(checkpoint),str(target),
             "--workers","0","--batch-size","3","--device","cuda","--no-compile",*flags]))
        infer.infer_single_zarr(args=opt,input_zarr=store,configured_model=net,
                                device=torch.device("cuda"),output_tiff=target)
        a=tifffile.imread(target)
    if a.shape!=data.shape[1:] or a.dtype!=np.uint8:
        raise RuntimeError("Unexpected Reader output dimensions or precision")
    return a


def run(inputs,checkpoint,out,names):
    import torch
    from vesuvius.ink_detection.inference import infer
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!="ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a":
        raise ValueError("Unexpected checkpoint")
    torch.manual_seed(427)
    net=infer.configure_single_model(checkpoint,amp_dtype="auto")
    net.model.cuda().eval()
    for name in names:
        if Path(name).name!=name or name in (".",".."):
            raise ValueError("Expected a crop ID")
        dest=out/name
        dest.mkdir(parents=True)
        ct=np.load(inputs/name/"pooled.npy",allow_pickle=False)
        maps={}
        for tag,transpose,pad,mirror in (("raw",False,0,False),("pad",False,96,False),
                ("transpose",True,0,False),("mirror",False,0,True),("mirror_t",True,0,True)):
            maps[tag]=align(predict(canvas(ct,transpose,pad),checkpoint,net,mirror),transpose,pad)
            np.save(dest/(tag+".npy"),maps[tag],allow_pickle=False)
            print(name,tag,hashlib.sha256(maps[tag].tobytes()).hexdigest(),flush=True)
        # Keep the half-byte resolution of an equal combination of restored native maps.
        for key,x,y in (("pair","raw","transpose"),("eight","mirror","mirror_t")):
            pred=(maps[x].astype("f4")+maps[y])/510
            np.save(dest/(key+".npy"),pred,allow_pickle=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","checkpoint","out"):p.add_argument(k,type=Path)
    p.add_argument("names",nargs="+")
    run(**vars(p.parse_args()))
