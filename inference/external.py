"""One fixed follow-up crop, no fitting and no archived table on the new scroll."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import ink
import proof
from proof_verify import verify_external


def check(independent,work):
    case = 'PHerc0814'
    target = independent/'inputs'/case
    tiles = independent/'tiles'/case
    score = independent/'scores'/(case+'.npy')
    support = target/'supervision.npy'
    work.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        d = Path(scratch)/case
        signature = proof.prepare(d,tiles,score,support,archived=False)
        print('Frozen PHerc0814 rankings',signature,flush=True)
        measured = proof.measure(d,target,tiles,score,signature)
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        result = dict(case=case,raw_sha256=sha(score),support_sha256=sha(support),
                      ink_sha256=sha(target/'inklabels.npy'),
                      checks={f'I{k:02}':v for k,v in enumerate(measured,1)})
    verify_external(result)
    ink.write_json(work/'external.json',result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('independent',type=Path)
    p.add_argument('work',type=Path)
    check(**vars(p.parse_args()))
