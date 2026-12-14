"""Make native uint8 score maps for the transfer replay from unmodified flat Reader v3."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import torch
import numpy as np
import tifffile
from vc_reader.reader import ZarrWriter
from vesuvius.ink_detection.inference import infer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","checkpoint","dest"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if digest!="ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a":
        raise ValueError("Check Reader v3 revision")
    torch.manual_seed(427)
    loaded=infer.configure_single_model(a.checkpoint,amp_dtype="auto")
    loaded.model.cuda().eval()
    a.dest.mkdir(parents=True)
    for case in ("PHerc0009B","PHerc0500P2","PHerc0841"):
        data=np.load(a.inputs/case/"pooled.npy",allow_pickle=False)
        with tempfile.TemporaryDirectory() as d:
            store=Path(d)/"input.zarr"
            writer=ZarrWriter.create(store,shape=data.shape,chunks=(24,128,128),dtype="u1")
            writer[:]=data
            del writer
            target=Path(d)/"raw.tif"
            options=infer.normalize_inference_paths(infer.parse_args([
                str(store),str(a.checkpoint),str(target),"--workers","0",
                "--batch-size","3","--device","cuda","--no-compile"]))
            infer.infer_single_zarr(args=options,input_zarr=store,configured_model=loaded,
                                    device=torch.device("cuda"),output_tiff=target)
            tile=tifffile.imread(target)
            np.save(a.dest/(case+"-native_state.npy"),tile,allow_pickle=False)
            print(case,hashlib.sha256(tile.tobytes()).hexdigest())


if __name__=="__main__":
    main()
