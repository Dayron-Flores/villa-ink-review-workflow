"""Compare PHerc0814 with the original kit replay reader offline."""
from pathlib import Path
import argparse
import hashlib
import json
import importlib.util
import tempfile

import zarr

HERE=Path(__file__).resolve().parent
SCRIPT='4f443a54e9b64a8e50f90d8bb670bdd118915043383838ef676df17cbb0c86e4'

def verify(kit,work):
    src=kit.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(src).hexdigest()!=SCRIPT:
        raise ValueError('Replay input reader differs from the verified revision.')
    source=importlib.util.spec_from_file_location('reference_kit_inputs',kit)
    mod=importlib.util.module_from_spec(source)
    source.loader.exec_module(mod)
    zarr.config.set({'async.concurrency':1,'threading.max_workers':1})
    specs=json.loads((HERE/'inputs.json').read_bytes())
    checks=json.loads((HERE/'file_hashes.json').read_bytes())
    with tempfile.TemporaryDirectory(dir=work) as folder:
        for name,spec in specs.items():
            mod.prepare(work/'raw',Path(folder),name,spec)
            for filename,digest in checks[name].items():
                a=Path(folder)/name/filename
                b=work/'inputs'/name/filename
                measured=hashlib.sha256(a.read_bytes()).hexdigest()
                if measured!=digest or hashlib.sha256(b.read_bytes()).hexdigest()!=digest:
                    raise ValueError('File mismatch '+filename)
                print('Verified',filename,digest)

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kit',type=Path,help='Path to replay/inputs/prepare.py from the reference kit')
    p.add_argument('work',type=Path)
    args=p.parse_args()
    verify(args.kit,args.work)
