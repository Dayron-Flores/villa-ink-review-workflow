"""Small boundary fixtures for the independent production commands."""
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage
import tifffile as tif

import production


class TestBands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_diagonal_bridge_and_hole(self):
        a = np.array([[1,0,1,0,1],[0,1,0,1,0],[1,0,1,0,1],[0,0,0,0,0],
                      [1,1,1,0,1],[1,0,1,0,0],[1,1,1,0,1]], dtype='f4')
        a[5,1] = np.nan
        np.save(self.d/'a.npy', a)
        for size in (1,2,3,7,9):
            out = self.d/str(size)
            production.regions(self.d/'a.npy', out, rows=size, area=3)
            ids = tif.imread(out/'regions.tif')
            self.assertEqual(ids[0,0], ids[2,4])
            self.assertEqual(ids[0,0], 1)
            self.assertEqual(ids[4,0], 2)
            self.assertEqual(ids[5,1], 0)
            self.assertFalse(ids[4:,4].any())
            self.assertEqual(json.loads((out/'summary.json').read_text())['retained'],2)

    def test_random_partitions(self):
        g = np.random.default_rng(42)
        for j, shape in enumerate([(7,1),(1,8),(33,29),(5,6)]):
            p = g.random(shape, dtype='f4')
            if j == 3:
                p[:] = 0
            np.save(self.d/'p.npy', p)
            ref, _ = ndimage.label(p>=.5,structure=np.ones((3,3)))
            for rows in (1,3,8):
                out = self.d/f'{j}-{rows}'
                production.regions(self.d/'p.npy', out, rows)
                np.testing.assert_array_equal(tif.imread(out/'regions.tif'),ref)

    def test_mask_runs_and_negative_rejection(self):
        labels = np.array([[0,1,1,0],[5,1,0,1],[0,1,1,1]],'i4')
        np.save(self.d/'ids.npy',labels)
        production.overlay(self.d/'ids.npy',self.d/'vector')
        objects = list(ET.parse(self.d/'vector/overlay.svg').getroot())
        self.assertEqual([x.attrib['id'] for x in objects],['region-1','region-5'])
        self.assertEqual([x.attrib['data-pixels'] for x in objects],['7','1'])
        labels[0,0] = -1
        np.save(self.d/'bad.npy',labels)
        with self.assertRaises(ValueError):
            production.overlay(self.d/'bad.npy',self.d/'invalid')
        self.assertFalse((self.d/'invalid').exists())


if __name__ == '__main__':
    unittest.main()
