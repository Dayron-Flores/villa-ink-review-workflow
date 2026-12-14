"""Preserve ink masks and ranks while changing confidence. No target fitting."""
from pathlib import Path
import argparse
import json
import numpy as np
import tifffile


def table(model, head="beta"):
    if head not in ("beta", "isotonic"):
        raise ValueError("Choose beta or isotonic")
    t = np.asarray(model["models"][head]["table"], dtype=np.float64)
    if t.shape != (256,) or not np.isfinite(t).all() or t.min()<0 or t.max()>1 or (np.diff(t)<0).any():
        raise ValueError("Expected 256 nondecreasing probability values")
    # Constrain the two halves then mix in a fixed positive slope to break ties.
    raw = np.arange(256)/255
    projected = np.where(raw<0.5, np.minimum(t,0.5), np.maximum(t,0.5))
    lut = (0.98*projected + 0.02*raw).astype(np.float32)
    if (np.diff(lut)<=0).any() or not (lut[127]<0.5<lut[128]):
        raise ValueError("Cannot preserve the byte order or operating point")
    return lut


def restore(a, lut):
    if a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError("Expected finite float32 values")
    k = np.searchsorted(lut,a)
    if (k==256).any() or not np.array_equal(lut[k],a):
        raise ValueError("Not an exact output of this table")
    return k.astype(np.uint8)


def convert(src, dst, lut, reverse=False, rows=128):
    if rows<1:
        raise ValueError("Rows per strip must be positive")
    src, dst = Path(src), Path(dst)
    if src.suffix.lower()==".npy":
        a = np.load(src, mmap_mode="r",allow_pickle=False)
    elif src.suffix.lower() in (".tif",".tiff"):
        with tifffile.TiffFile(src) as f:
            if len(f.pages)!=1 or f.pages[0].tags.valueof("Orientation",1)!=1:
                raise ValueError("Expected one top-left grayscale TIFF")
        a = tifffile.memmap(src,mode="r")
    else:
        raise ValueError("Supply a byte NPY or a memory-mappable TIFF")
    if a.ndim!=2 or not a.size or a.dtype!=np.dtype("f4" if reverse else "u1"):
        raise ValueError("Incorrect dimensions or dtype")
    if dst.suffix.lower() not in (".tif",".tiff"):
        raise ValueError("Output must be TIFF")
    # Create exclusively. Remove only this new file if inverse validation fails.
    def blocks():
        for i in range(0,len(a),rows):
            slab = a[i:i+rows]
            yield (restore(slab,lut) if reverse else lut[slab]).tobytes()
    f = dst.open("xb")
    try:
        with f:
            tifffile.imwrite(f,blocks(),shape=a.shape,dtype="u1" if reverse else "f4",
                photometric="minisblack",rowsperstrip=min(len(a),rows),
                bigtiff=a.size*(1 if reverse else 4)>2**32-2**25,metadata=None)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","src","dst"):
        p.add_argument(k,type=Path)
    p.add_argument("--head",choices=["beta","isotonic"],default="beta")
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--rows",type=int,default=128)
    args=p.parse_args()
    t=table(json.loads(args.model.read_text()),args.head)
    convert(args.src,args.dst,t,args.reverse,args.rows)
