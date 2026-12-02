import math
import unittest
from itertools import permutations
from lia.leite import evaluate, rectangle_volume, ellipsoid_volume, ball_volume, gaussian_2sigma_volume

def audit(v, f=None, p=None, n=2):
    return evaluate(v, f if f is not None else [n]*len(v),
                    p if p is not None else [3]*len(v), ambient_dimension=n,
                    counting_convention='Test: declared local scalar counts',
                    volume_convention='Test: common normalized space')

class TestIndex(unittest.TestCase):
    def test_equal_volumes(self):
        r=audit([.04,.04,.04]); self.assertEqual(r.equilibrium,1); self.assertAlmostEqual(r.index,4/27)
    def test_unit_case(self): self.assertEqual(audit([.1],[1],[1],1).index,1)
    def test_formula(self):
        r=audit([.04,.16,.28],[1,2,2],[2,4,6]); s=[v/(.28+1e-6) for v in [.04,.16,.28]]
        mean=sum(s)/3; expected=1-4*sum((x-mean)**2 for x in s)/3
        self.assertAlmostEqual(r.equilibrium,expected); self.assertAlmostEqual(r.index,expected*((5/3+3+4)/(3*(5/3)*3*4)))
    def test_imbalance(self): self.assertLess(audit([.001,.03,.2]).index,audit([.1]*3).index)
    def test_complexity(self): self.assertLess(audit([.1]*3,p=[30]*3).index,audit([.1]*3).index)
    def test_partition_count(self): self.assertLess(audit([.1]*4).index,audit([.1]*2).index)
    def test_feature_count(self): self.assertLess(audit([.1]*2,[2,2]).index,audit([.1]*2,[1,1]).index)
    def test_permutation(self):
        triplets=[(.1,2,4),(.02,1,1),(.2,2,7)]; expected=audit(*zip(*triplets)).index
        for x in permutations(triplets): self.assertAlmostEqual(audit(*zip(*x)).index,expected)
    def test_all_zero(self):
        r=audit([0,0]); self.assertEqual(r.equilibrium,1); self.assertTrue(r.warnings)
    def test_point_and_cube(self):
        r=audit([0,1],n=2); self.assertAlmostEqual(r.equilibrium,1-(1/(1+1e-6))**2); self.assertGreater(r.equilibrium,0)
    def test_single_partition_warning(self): self.assertTrue(audit([.1]).warnings)
    def test_high_dimension(self): self.assertTrue(math.isfinite(audit([0,0],n=150).index))
    def test_box(self): self.assertAlmostEqual(rectangle_volume([.1,.2],[.4,.6]),.12)
    def test_degenerate_box(self): self.assertEqual(rectangle_volume([.1,.2],[.1,.6]),0)
    def test_ellipse(self): self.assertAlmostEqual(ellipsoid_volume([.2,.3]),.06*math.pi)
    def test_ball(self): self.assertAlmostEqual(ball_volume(.25,3),4*math.pi*.25**3/3)
    def test_gaussian(self): self.assertAlmostEqual(gaussian_2sigma_volume([.1,.2]),.08*math.pi)
    def test_invalid_volumes(self):
        for v in ([],[-1],[float('nan')],[float('inf')],[True]):
            with self.subTest(v=v), self.assertRaises(ValueError): audit(v)
    def test_invalid_counts(self):
        for f,p in [([3],[1]),([0],[1]),([1],[]),([1],[0]),([1.5],[1])]:
            with self.subTest(f=f,p=p), self.assertRaises(ValueError): audit([.1],f,p)
    def test_invalid_geometry(self):
        for args in [([.2],[.1]),([0],[1.2]),([0,0],[1])]:
            with self.subTest(args=args), self.assertRaises(ValueError): rectangle_volume(*args)
        with self.assertRaises(ValueError): gaussian_2sigma_volume([0])
    def test_no_silent_convention(self):
        with self.assertRaises(ValueError): evaluate([1],[1],[1],ambient_dimension=1,counting_convention='',volume_convention='box')
    def test_underflow(self):
        with self.assertRaises(FloatingPointError): rectangle_volume([0]*500,[.01]*500)

if __name__=='__main__': unittest.main()
