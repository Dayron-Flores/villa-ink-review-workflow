"""Verify the low-cost deployment path has the same output as the joint replay."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run(inputs, original, extra, selection):
    root = original/'training/scores'
    cmd = [sys.executable,'-B',str(Path(__file__).with_name('risk.py'))]
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp)/'model.json'
        files = [inputs/'PHerc0009B'/n for n in ('inklabels.npy','supervision.npy','validation.npy')]
        subprocess.run(cmd+['fit',root/'PHerc0009B-native_state.npy',*files,model],check=True)
        for case,spec in json.loads(selection.read_text())['cases'].items():
            score = root/(case+'-native_state.npy') if '-' not in case else extra/'scores'/(case+'.npy')
            support = (inputs if '-' not in case else extra/'inputs')/case/'supervision.npy'
            for arm in ['risk','risk_supported']:
                path = Path(tmp)/f'{case}-{arm}.csv'
                flags = ['--support',support] if arm.endswith('supported') else []
                subprocess.run(cmd+['rank',model,score,path]+flags,check=True)
                with path.open() as f:
                    cells = [int(r['y0'])//128*8+int(r['x0'])//128 for r in csv.DictReader(f)]
                if cells!=spec['indices'][arm]:
                    raise RuntimeError(f'Different review windows in {case} {arm}')
            print(case,'score-only and support-weighted CLI rankings match')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','original','extra','selection'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
