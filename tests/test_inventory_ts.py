"""Independent numerical cases for inventory, geometry and TS extensions."""
import math, unittest
from dataclasses import replace
from lia import *
from lia.criteria import pair_geometry, consequent_similarity

def rule(i,c=(.25,.25),s=(.2,.2),v=(.1,.4,.6),cov=None):
    return Rule(i,tuple(Term(j,'projected_gaussian' if cov else 'gaussian',(x,z)) for j,(x,z) in enumerate(zip(c,s))),Consequent('affine',v),'AND','test',cov)
def snap(*rs,domain=((0.,1.),)*2,identity='persistent'):
    return Snapshot('TS',rs,domain,'fixed reference coordinates',task='regression',evolving=True,identity_semantics=identity)
def groups(*ids):return {i:[CountGroup('local coefficients',3,'explicit test'),CountGroup('other',4,'explicit test')] for i in ids}

class InventoryTests(unittest.TestCase):
    def test_covariance_diagonal(self):self.assertAlmostEqual(covariance_ellipsoid_volume(((.04,0),(0,.09))),math.pi*.4*.6)
    def test_covariance_correlation(self):self.assertAlmostEqual(covariance_ellipsoid_volume(((.04,.032),(.032,.04)))/covariance_ellipsoid_volume(((.04,0),(0,.04))),.6)
    def test_non_spd(self):
        for c in [((1,2),(2,1)),((1,.1),(.2,1)),((1,1),(1,1)),((1,0,0),(0,1,0))]:
            with self.subTest(c=c),self.assertRaises(ValueError):covariance_ellipsoid_volume(c)
    def test_full_cross_reference(self):
        a=(0.,0.);b=(.2,.2);c=((.04,.032),(.032,.04));self.assertAlmostEqual(center_cross_full(a,c,b,c),math.exp(-.5*(2*.2**2/(.04+.032))))
    def test_full_cross_diagonal(self):
        c=((.04,0),(0,.09));a=(.1,.1);b=(.2,.3)
        self.assertAlmostEqual(center_cross_full(a,c,b,c),math.exp(-.5*(.1**2/.04+.2**2/.09)))
    def test_covariance_matches_projection(self):
        with self.assertRaises(ValueError):snap(rule('a',cov=((.09,0),(0,.04))))
    def test_projection_shape(self):
        with self.assertRaises(ValueError):Term(0,'projected_gaussian',(.2,-.1))
    def test_full_cross_in_report(self):
        c=((.04,.032),(.032,.04));s=snap(rule('a',cov=c),rule('b',c=(.45,.45),cov=c));r=audit(s,policy=Policy(target_range=1.,epsilon=.135));self.assertAlmostEqual(r.by_id('rules.center_cross').value,center_cross_full((.25,.25),c,(.45,.45),c));self.assertEqual(r.by_id('rules.overlap').status,Status.UNKNOWN);self.assertEqual(r.by_id('partition.completeness').status,Status.FAIL);self.assertEqual(r.by_id('rules.consistency').status,Status.MEASURED)
    def test_inventory_id_alignment(self):
        s=snap(rule('a'),rule('b'));g=gaussian_inventory(s,groups('a','b'),counting_convention='local counts');e=g.evidence(replace(s,rules=s.rules[::-1]));self.assertEqual(e.rule_ids,('b','a'));self.assertEqual(e.parameter_counts,(7,7));self.assertEqual(e.count_breakdown[0][0][0],'local coefficients')
    def test_stale_geometry_rejected(self):
        s=snap(rule('a'));g=gaussian_inventory(s,groups('a'),counting_convention='local');e=g.evidence(s);new=snap(rule('a',s=(.3,.3)))
        with self.assertRaises(ValueError):g.evidence(new)
        with self.assertRaises(ValueError):AuditInput(new,granules=e)
    def test_shared_excluded(self):
        s=snap(rule('a'),rule('b'));g=gaussian_inventory(s,groups('a','b'),counting_convention='local counts',shared_groups=[CountGroup('P',16,'matrix')]);a=audit(AuditInput(s,granules=g.evidence(s)));d=a.by_id('leite.index').details;self.assertEqual(d['mean_parameters'],7);self.assertEqual(d['shared_count_breakdown'][0][1],16)
    def test_reject_unknown_ids(self):
        s=snap(rule('a'));g=gaussian_inventory(s,groups('a'),counting_convention='local');
        with self.assertRaises(ValueError):g.evidence(snap(rule('b')))
    def test_reject_incomplete_counts(self):
        s=snap(rule('a'),rule('b'))
        with self.assertRaises(ValueError):gaussian_inventory(s,groups('a'),counting_convention='local')
    def test_reject_duplicate_groups(self):
        with self.assertRaises(ValueError):GranuleInventory('a',(0,),.1,(CountGroup('p',1,'x'),CountGroup('p',1,'x')))
    def test_reject_false_breakdown(self):
        with self.assertRaises(ValueError):GranularEvidence(('a',),(.1,),(1,),(2,),'counts','vol','space',((('g',1,'x'),),))
    def test_reject_auxiliary_geometry(self):
        s=replace(snap(rule('a')),geometry_role='auxiliary')
        with self.assertRaises(ValueError):gaussian_inventory(s,groups('a'),counting_convention='local')
    def test_reject_mixed_units(self):
        s=snap(rule('a'),domain=((0.,2.),(0.,1.)))
        with self.assertRaises(ValueError):gaussian_inventory(s,groups('a'),counting_convention='local')
    def test_equal_marginals_different_volume(self):
        a=snap(rule('a',cov=((.04,0),(0,.04))),rule('b',cov=((.04,.032),(.032,.04))));g=gaussian_inventory(a,groups('a','b'),counting_convention='local');e=g.evidence(a);self.assertAlmostEqual(e.volumes[1]/e.volumes[0],.6);self.assertLess(audit(AuditInput(a,granules=e)).by_id('leite.index').details['equilibrium'],1)

class AffineTests(unittest.TestCase):
    def test_identical(self):self.assertEqual(affine_similarity((1.,2.,3.),(1.,2.,3.),((0,1),(0,1)),10.),1.)
    def test_intercept_shift(self):self.assertAlmostEqual(affine_similarity((.1,1.),(.6,1.),((0,1),),1.),.5)
    def test_opposite_slopes(self):self.assertLess(affine_similarity((0.,10.),(0.,-10.),((0,1),),1.),.1)
    def test_perpendicular(self):self.assertAlmostEqual(affine_similarity((0.,1.),(0.,-1.),((0,1),),1.),.5)
    def test_range_invariance(self):
        a=(.1,.2,.3);b=(.4,.8,-.4);d=((0.,1.),)*2
        # Convert x to units 10x + 2; 20x + 3, y to 100y. Intercepts include translation.
        def f(v):return (100*(v[0]-v[1]*.2-v[2]*.15),10*v[1],5*v[2])
        self.assertAlmostEqual(affine_similarity(a,b,d,1.),affine_similarity(f(a),f(b),((2.,12.),(3.,23.)),100.))
    def test_regression_consistency(self):
        s=snap(rule('a',v=(.1,1.,1.)),rule('b',v=(.9,-1.,-1.)));r=audit(s,policy=Policy(target_range=1.));self.assertLess(r.by_id('rules.consistency').value,.5);self.assertEqual(r.by_id('rules.consistency').status,Status.MEASURED)
    def test_missing_target_range(self):self.assertEqual(audit(snap(rule('a'),rule('b'))).by_id('rules.consistency').status,Status.UNKNOWN)
    def test_affine_dim(self):
        with self.assertRaises(ValueError):snap(rule('a',v=(1.,2.)))
    def test_contiguous_slopes(self):
        a=snap(rule('a',v=(.1,2.,-3.)));b=snap(rule('a',v=(.1,-4.,1.)));r=audit(AuditInput(b,history=(TimedSnapshot(1,a),TimedSnapshot(2,b)))).by_id('temporal.affine_impact');self.assertEqual(r.status,Status.MEASURED);self.assertEqual(r.details['per_rule']['a']['sum_absolute_slopes'],[6.,4.]);self.assertEqual(r.details['per_rule']['a']['relative'],[.6,.4])
    def test_sparse_slopes_unknown(self):
        s=snap(rule('a'));r=audit(AuditInput(s,history=(TimedSnapshot(1,s),TimedSnapshot(3,s)))).by_id('temporal.affine_impact');self.assertEqual(r.status,Status.UNKNOWN)
    def test_zero_slopes(self):
        s=snap(rule('a',v=(.1,0.,0.)));r=audit(AuditInput(s,history=(TimedSnapshot(1,s),TimedSnapshot(2,s)))).by_id('temporal.affine_impact');self.assertIsNone(r.details['per_rule']['a']['relative'])
if __name__=='__main__':unittest.main()
