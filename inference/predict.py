"""Generate float Reader v3 maps from two prepared CT crops on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from vesuvius.ink_detection.inference import infer


READER = 'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'
CASES = ('PHerc0500P2', 'PHerc0841')


def tile_recipe(starts=(3,4,5)):
    sources = []
    for z in starts:
        tiles = [dict(path=f'{z}-{y}-{x}.npy', offset=[y, x])
                 for y in (0, 320, 640) for x in (0, 320, 640)]
        sources.append(dict(name=f'depth_{z}', scale=1, tiles=tiles))
    return dict(shape=[1024, 1024], feather=64, quorum=min(2,len(starts)), sources=sources)


@torch.inference_mode()
def run(inputs, checkpoint, dest, *, starts=(3,4,5), cases=CASES):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != READER:
        raise ValueError('Expected the published Reader v3 checkpoint')
    torch.set_num_threads(4)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    model = infer.configure_single_model(checkpoint, amp_dtype='auto')
    if model.preprocessing != 'tifxyz_robust':
        raise ValueError('Wrong normalization recipe')
    net = model.model.model.cpu().float().eval()
    for case in cases:
        volume = np.load(inputs / case / 'pooled.npy', allow_pickle=False)
        if volume.shape != (24, 1024, 1024) or volume.dtype != np.uint8:
            raise ValueError('Expected a 24 x 1024 x 1024 prepared uint8 crop')
        out = dest / case
        out.mkdir(parents=True, exist_ok=False)
        for start in starts:
            for y in (0, 320, 640):
                for x in (0, 320, 640):
                    raw = volume[start:start+17, y:y+384, x:x+384].copy()
                    tile = infer.normalize_flat_patch(raw, model.preprocessing)
                    data = torch.as_tensor(tile, dtype=torch.float32)[None, None]
                    p = net(data)['ink'][0, 0].float().sigmoid().numpy()
                    if p.shape != (384, 384) or not np.isfinite(p).all():
                        raise ValueError('Unexpected model output')
                    np.save(out / f'{start}-{y}-{x}.npy', p, allow_pickle=False)
            print(case, start, 'done', flush=True)
        (out / 'recipe.json').write_text(json.dumps(tile_recipe(starts), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'checkpoint', 'dest'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
