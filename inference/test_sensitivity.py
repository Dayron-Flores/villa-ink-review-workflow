"""Small independent edge cases for saved intervals and map change review."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile as tif

import sensitivity


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def save(self,name,values):
        path = self.d/(name+'.npy')
        np.save(path,np.array(values,dtype='f4'))
        return path

    def test_intervals_require_two_sources_and_quorum(self):
        a = self.save('a',[[0,0,.4],[.1,1,np.nan]])
        b = self.save('b',[[0,1,.6],[.5,1,np.nan]])
        c = self.save('c',[[0,.5,np.nan],[.4,1,.9]])
        spec = dict(shape=[2,3],sources=[dict(name=p.stem,tiles=[dict(path=p.name)],scale=1)
                                           for p in (a,b,c)])
        path = self.d/'recipe.json'
        for n in (1,2,3):
            path.write_text(json.dumps(dict(**spec,quorum=n)))
            cache,state = self.d/f'cache{n}',self.d/f'state{n}'
            sensitivity.intervals(path,cache,rows=1)
            sensitivity.classify(cache,state,rows=2)
            result = tif.imread(state/'state.tif')
            np.testing.assert_array_equal(result,[[0,127,64 if n==3 else 127],[127,255,64]])

    def test_exact_endpoint(self):
        lower = np.array([[.25,.25,.5,np.nan]])
        upper = np.array([[.25,.5,.75,np.nan]])
        np.testing.assert_array_equal(sensitivity.states(lower,upper,.5),[[0,127,255,64]])
        np.testing.assert_array_equal(sensitivity.states(lower,upper,.25),[[255,255,255,64]])

    def test_reject_inconsistent_bounds(self):
        lo = np.array([[.5,.75]])
        for hi in (np.array([[.2,.9]]),np.array([[np.nan,.9]]),np.array([[2,1]])):
            with self.assertRaises(ValueError):
                sensitivity.states(lo,hi)

    def test_rank_changes_and_ignore_unsupported(self):
        old = self.save('a',[[0,1,1],[0,np.nan,1],[1,1,0]])
        new = self.save('b',[[1,0,1],[0,1,0],[1,0,1]])
        support = self.save('s',[[1,0,1],[0,1,1],[1,0,1]])
        out = self.d/'changes'
        sensitivity.migration(old,new,out,support=support,side=2,budget=4)
        with (out/'changes.csv').open() as f:
            rows = list(csv.DictReader(f))
        # Equal priorities use row-major order. No candidates are added to fill the cap.
        self.assertEqual([(r['y0'],r['x0']) for r in rows],[('0','0'),('0','2'),('2','2')])
        self.assertEqual([r['added'] for r in rows],['1','0','1'])
        self.assertEqual([r['removed'] for r in rows],['0','1','0'])
        summary = json.loads((out/'summary.json').read_text())
        self.assertEqual(summary['total_changes'],3)
        self.assertEqual(summary['selected'],3)

    def test_zero_changes_and_reject_unknown_scale(self):
        old = self.save('a',[[.5,.75],[0,1]])
        sensitivity.migration(old,old,self.d/'no-change')
        self.assertEqual(json.loads((self.d/'no-change/summary.json').read_text())['selected'],0)
        invalid = self.save('b',[[128,.5],[0,.25]])
        with self.assertRaises(ValueError):
            sensitivity.migration(old,invalid,self.d/'invalid')
        self.assertFalse((self.d/'invalid').exists())


if __name__ == '__main__':
    unittest.main()
