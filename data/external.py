"""Fixed additional crop. Run the existing policies on copies without any fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from proof import (archives, controls_audit, native_control, selection,
                   villa_schedule, weight_control)


def run(root, work):
    name = "PHerc0814"
    frozen = {"adaptive.py":"7313f20e367278c7ff0451d6ef41bee4c24a2f38bf2c459ab00740d0d98c3a59",
              "proof.py":"f2f92ed6c7ada0e5f9822d5969e575e6197fe3e802ffa3bd3ae20aa7dfaeb807"}
    for file, expected in frozen.items():
        assert hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() == expected
    spec = json.loads((Path(__file__).resolve().parents[1]/"independent"/"inputs.json").read_bytes())[name]
    assert spec["source_depth"] == 109 and spec["source_z_half_open"] == [4,100]
    inputs = root/"inputs"
    def source(key):
        a = np.load(inputs/name/(key+".npy"), mmap_mode="r",allow_pickle=False)
        label = dict(native="native",pooled="stack.npy").get(key,f"labels/{key}.png")
        assert hashlib.sha256(a).hexdigest() == spec["checksums"][label]
        return a
    score = np.load(root/"scores"/(name+".npy"),mmap_mode="r",allow_pickle=False)
    score_digest = hashlib.sha256(score).hexdigest()
    vol = source("pooled")
    assert len(source("native")) == 109
    ink, sup, val = [source(k)>0 for k in ("inklabels","supervision","validation")]
    r, timing = {},{}
    dense,sparse,review = selection(ink,sup,val,score,r)
    r["D05"] = controls_audit(vol,ink,sup,score)
    r["D06"] = weight_control(score,ink,sup,dense)
    r["D07"] = native_control(argparse.Namespace(inputs=inputs),name,vol,review)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        villa_schedule(Path(scratch),vol,dense,r,timing)
        r["D10"] = archives(Path(scratch),vol,ink,sup,dense,sparse,r,timing)
    for key in ("native","pooled","inklabels","supervision","validation"):
        source(key)
    assert hashlib.sha256(score).hexdigest() == score_digest
    return dict(crop=name, methods=frozen, original_sha256=spec["checksums"],
                reader_sha256=score_digest, results=r)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root",type=Path)
    args.add_argument("work",type=Path)
    opt = args.parse_args()
    opt.work.mkdir()
    report = run(opt.root,opt.work)
    (opt.work/"external.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
