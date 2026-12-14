"""Optional actual CPU rerun of the previously selected depth on six transfer crops."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile as tif

import depth_plan
import ink
import predict
from proof_verify import CASES


def run(inputs, original, extra, reader, output):
    result = {}
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        tmp = Path(temp)
        calibration = inputs/CASES[0]
        depth_plan.choose(original/'inference/tiles'/CASES[0]/'recipe.json',
                          calibration/'inklabels.npy',calibration/'supervision.npy',tmp/'plan')
        start = json.loads((tmp/'plan/selection.json').read_bytes())['start']
        if start!=5:
            raise ValueError('Historical selection changed')
        dest = tmp/'predicted'
        for root,names in ((inputs,CASES[1:2]),(extra/'inputs',CASES[2:])):
            predict.run(root,reader,dest,starts=(start,),cases=names)
            for name in names:
                full = (original/'inference/tiles' if name==CASES[1] else extra/'tiles')/name
                members = sorted((dest/name).glob('*.npy'))
                baseline = sorted(full.glob('*.npy'))
                if len(members)!=9 or len(baseline)!=27:
                    raise ValueError('Unexpected number of tiles')
                digest = hashlib.sha256()
                for path in members:
                    data = path.read_bytes()
                    if data!=(full/path.name).read_bytes():
                        raise ValueError(f'Prediction differs for {name} {path.name}')
                    digest.update(data)
                out = tmp/('map-'+name)
                ink.fuse(dest/name/'recipe.json',out,rows=83)
                merged = tif.imread(out/'probability.tif')
                eligible = np.load(root/name/'supervision.npy')>0
                truth = np.load(root/name/'inklabels.npy')>0
                loss = float(np.mean((merged[eligible].astype('f8')-truth[eligible])**2))
                result[name] = dict(start=start, original_tiles=len(baseline),
                    new_forwards=len(members), exact_matches=len(members),
                    concatenated_sha256=digest.hexdigest(), selected_brier=loss)
    ink.write_json(output/'depth_recheck.json',result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','original','extra','reader','output'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
