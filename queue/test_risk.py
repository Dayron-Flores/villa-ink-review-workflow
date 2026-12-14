"""Small independent checks on the score-only and conditional tables."""
import unittest
import numpy as np
import risk


class Risk(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[127,128,255,1],[127,128,255,0]],'u1')
        self.y = np.array([[0,0,1,1],[0,0,0,0]],'u1')
        self.m = np.ones_like(self.y)
        self.v = np.zeros_like(self.y)

    def test_side_of_cutoff(self):
        model = risk.fit(self.p,self.y,self.m,self.v)
        probability = risk.estimate(model,self.p)
        self.assertEqual(model['errors'],4)
        self.assertAlmostEqual(probability[0,0],32/66)
        self.assertAlmostEqual(probability[0,1],34/66)
        self.assertEqual(model['raw'][10],.5)

    def test_excluded_labels(self):
        self.m[0,1] = 0
        self.v[0,2] = 1
        result = risk.fit(self.p,self.y,self.m,self.v)
        self.y[0,1:3] ^= 1
        self.assertEqual(result,risk.fit(self.p,self.y,self.m,self.v))

    def test_unseen_depth_cells(self):
        depth = np.zeros_like(self.p,'f4')
        first = risk.fit(self.p,self.y,self.m,self.v)
        joint = risk.fit(self.p,self.y,self.m,self.v,depth)
        np.testing.assert_array_equal(risk.estimate(first,self.p),
            risk.estimate(joint,self.p,np.ones_like(depth)))

    def test_order_and_mask(self):
        basic = np.ones((4,4))
        np.testing.assert_array_equal(risk.select(basic,2,2),[0,1])
        basic[:2] = 0
        np.testing.assert_array_equal(risk.select(basic,2,2),[2,3])
        basic[2:,2:] = 3
        np.testing.assert_array_equal(risk.select(basic,2,2),[3,2])

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            risk.fit(self.p,self.y,self.m,self.m)
        with self.assertRaises(ValueError):
            risk.fit(self.p.astype('f4'),self.y,self.m,self.v)
        with self.assertRaises(ValueError):
            risk.fit(self.p,self.y,self.m,self.v,np.full_like(self.p,np.nan,dtype='f4'))
        with self.assertRaises(ValueError):
            risk.select(self.p,4,3)


if __name__ == '__main__':
    unittest.main()
