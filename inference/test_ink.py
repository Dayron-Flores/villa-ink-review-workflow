"""Small offline regression cases for the public command functions."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile as tif

import ink


class TestInk(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.a = np.array([[0, .25, .6], [.75, 1, .9]], dtype='f4')
        self.p = self.array('a', self.a)
        self.y = self.array('target', (self.a > 0.5).astype('u1'))
        self.use = self.array('use', np.ones(self.a.shape, bool))

    def array(self, name, data):
        path = self.d / (name + '.npy')
        np.save(path, data, allow_pickle=False)
        return path

    def cfg(self, entries, shape=(2, 3), **kw):
        path = self.d / 'recipe.json'
        sources = [dict(name=str(i), tiles=[dict(path=key)], scale=1)
                   if isinstance(key, str) else key for i, key in enumerate(entries)]
        ink.write_json(path, dict(shape=shape, sources=sources, **kw))
        return path

    def test_explicit_scale_for_dark_rows(self):
        a = np.array([[0, 1, 0], [1, 255, 0]], dtype=np.float32)
        tif.imwrite(self.d / 'test.tif', a, compression='deflate')
        f = self.cfg([dict(name='x', scale=255, tiles=[dict(path='test.tif')])])
        for rows in (1, 2):
            ink.fuse(f, self.d / str(rows), rows)
            out = tif.imread(self.d / str(rows) / 'probability.tif')
            np.testing.assert_array_equal(out, a/255)

    def test_no_quantization(self):
        a = self.a.copy()
        a[0, 0] = .499999
        self.array('x', a)
        ink.fuse(self.cfg(['x.npy']), self.d / 'out')
        np.testing.assert_array_equal(tif.imread(self.d / 'out/probability.tif'), a)

    def test_nodata_and_quorum(self):
        b = self.a.copy()
        b[0, 0] = np.nan
        b[0, 1] = 0
        self.array('b', b)
        ink.fuse(self.cfg(['a.npy', 'b.npy'], quorum=2), self.d / 'out')
        p = tif.imread(self.d / 'out/probability.tif')
        self.assertTrue(np.isnan(p[0, 0]))
        self.assertEqual(p[0, 1], .125)
        self.assertEqual(tif.imread(self.d / 'out/split.tif')[0, 0], 127)
        self.assertTrue(np.isnan(tif.imread(self.d / 'out/disagreement.tif')[0, 0]))

    def test_weights_and_split(self):
        self.array('b', 1-self.a)
        cfg = self.cfg(['a.npy', dict(name='b', scale=1, weight=3, tiles=[dict(path='b.npy')])])
        ink.fuse(cfg, self.d / 'out')
        self.assertEqual(tif.imread(self.d / 'out/probability.tif')[0, 0], .75)
        self.assertAlmostEqual(tif.imread(self.d / 'out/disagreement.tif')[0, 0], np.sqrt(3)/4)
        self.assertTrue((tif.imread(self.d / 'out/split.tif') == 255).all())

    def test_profile_identity(self):
        self.array('poor', 1-self.a)
        f = self.cfg(['a.npy', 'poor.npy'])
        ink.learn(f, self.y, self.use, self.d / 'cal')
        profile = self.d / 'cal/weights.json'
        fit = json.loads(profile.read_text())
        self.assertGreater(fit['weights']['0'], .9)
        self.assertLess(fit['brier'], fit['equal_brier'])
        with self.assertRaises(ValueError):
            ink.fuse(self.cfg(['a.npy']), self.d / 'out', weights=profile)

    def test_seam(self):
        self.array('left', np.zeros((2, 4)))
        self.array('right', np.ones((2, 4)))
        f = self.cfg([dict(name='x', scale=1, tiles=[
            dict(path='left.npy'), dict(path='right.npy', offset=[0, 2])])],
            shape=(2, 6), feather=2)
        ink.fuse(f, self.d / 'out', rows=1)
        np.testing.assert_allclose(tif.imread(self.d / 'out/probability.tif')[0],
                                   [0, 0, 1/3, 2/3, 1, 1])
        self.assertTrue((tif.imread(self.d / 'out/sources.tif') == 1).all())

    def test_native_mass(self):
        a = np.array([[1, 1, np.nan], [0, 0, 1]], dtype='f4')
        ink.pyramid(self.array('odd', a), self.d / 'pyr', 2)
        with tif.TiffFile(self.d / 'pyr/pyramid.tif') as f:
            self.assertAlmostEqual(float(f.pages[0].pages[1].asarray()[0, 0]), .6)

    def test_review_order_and_support(self):
        a = np.array([[.4, np.nan, .4], [.2, np.nan, .1]])
        ink.queue(self.array('x', a), self.d / 'out', side=1, limit=2)
        with (self.d / 'out/review.csv').open() as f:
            self.assertEqual([(r['y0'], r['x0']) for r in csv.DictReader(f)], [('0','0'),('0','2')])

    def test_cutoff_groups_ties(self):
        a = self.array('tied', np.array([[.1,.1,.4],[.4,.4,.4]]))
        ink.fit(a, self.y, self.use, self.d / 'cal')
        f = self.d / 'cal/cutoff.json'
        self.assertEqual(json.loads(f.read_text())['f1'], 1.0)
        ink.trace(a, self.d / 'out', profile=f)
        np.testing.assert_array_equal(tif.imread(self.d / 'out/ink.tif') > 0, self.a > .5)

    def test_hysteresis_seed_and_area(self):
        a = np.array([[1,0,0,0,.4], [0,.45,0,0,.45], [0,0,0,0,0], [1,0,0,0,0]])
        ink.trace(self.array('p', a), self.d / 'out', threshold=.7, grow=.4, area=2)
        self.assertEqual(tif.imread(self.d / 'out/ink.tif').sum(), 510)
        self.assertEqual(tif.imread(self.d / 'out/regions.tif')[1, 1], 1)

    def test_reject_bad_inputs_without_partial_result(self):
        self.array('bad', [[0, 0, 0], [0, 0, np.inf]])
        with self.assertRaises(ValueError):
            ink.fuse(self.cfg(['bad.npy']), self.d / 'out', rows=1)
        self.assertFalse((self.d / 'out').exists())
        self.array('cube', np.zeros((2, 3, 3)))
        with self.assertRaises(ValueError):
            ink.fuse(self.cfg(['cube.npy']), self.d / 'out')
        with self.assertRaises(ValueError):
            ink.fuse(self.cfg(['a.npy'], quorum=2), self.d / 'out')
        with self.assertRaises(ValueError):
            ink.fuse(self.cfg(['a.npy'], shape=(1,3)), self.d / 'out')

    def test_never_replace_old_output(self):
        folder = self.d / 'out'
        folder.mkdir()
        (folder / 'note').write_text('keep')
        with self.assertRaises(FileExistsError):
            ink.fuse(self.cfg(['a.npy']), folder)
        self.assertEqual((folder / 'note').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
