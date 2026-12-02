"""Dependency-free checks. Deliberate layout fixtures, NOT native trained models."""
import unittest, math,tempfile,hashlib,json
from pathlib import Path
from dataclasses import replace
from lia import *
from lia.kaike import row_groups,numeric_slots,LAYOUTS,check_source,_git_blob
from lia.criteria import partition_min,Unavailable

class RelativeTests(unittest.TestCase):
    def test_normalization(self):
        r=relative_jj({'a':.03,'b':.06,'c':.015},cohort_id='matched task')
        self.assertEqual(r.denominator,.06);self.assertEqual([x.relative for x in r.rows],[.5,1.,.25]);self.assertTrue(r.complete)
    def test_ties(self):self.assertEqual([x.relative for x in relative_jj({'a':.2,'b':.2},cohort_id='t').rows],[1.,1.])
    def test_missing_strict(self):
        r=relative_jj({'a':.1,'b':None},cohort_id='c');self.assertFalse(r.complete);self.assertIsNone(r.denominator);self.assertIsNone(r.rows[0].relative)
    def test_missing_explicit(self):
        r=relative_jj({'a':.1,'b':None},cohort_id='c',allow_partial=True);self.assertFalse(r.complete);self.assertEqual(r.rows[0].relative,1.);self.assertIsNone(r.rows[1].relative)
    def test_zero(self):self.assertIsNone(relative_jj({'a':0.,'b':0.},cohort_id='c').denominator)
    def test_zero_with_positive(self):self.assertEqual(relative_jj({'a':0.,'b':.1},cohort_id='c').rows[0].relative,0.)
    def test_bad_values(self):
        for v in (-.1,1.1,float('nan'),float('inf'),True):
            with self.subTest(v=v), self.assertRaises(ValueError):relative_jj({'a':v},cohort_id='c')
    def test_empty(self):
        with self.assertRaises(ValueError):relative_jj({},cohort_id='c')
    def test_blank_name(self):
        with self.assertRaises(ValueError):relative_jj({'':.1},cohort_id='c')
    def test_formula_unchanged_two_granules(self):
        r=evaluate([.5,.5],[1,1],[1,1],ambient_dimension=1,counting_convention='count',volume_convention='shape');self.assertAlmostEqual(r.index,2/3)
    def test_export(self):
        r=relative_jj({'a<script>':.1,'b':.2},cohort_id='c')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r.export_json(p/'r.json');r.export_html(p/'r.html');r.export_csv(p/'r.csv');r.export_latex(p/'r.tex');self.assertIn('&lt;script&gt;', (p/'r.html').read_text());self.assertEqual(json.loads((p/'r.json').read_text())['denominator'],.2)


def sample(name='m',task='regression',geometry_role='antecedent',family='gaussian'):
    c=Consequent('affine',(0.,1.)) if task=='regression' else Consequent('raw_scores',(0.,1.))
    s=Snapshot(name,(Rule('R1',(Term(0,family,(.3,.2),weight=1.),),c,'AND'),Rule('R2',(Term(0,family,(.7,.2),weight=1.),),c,'AND')),((0.,1.),),'shared coordinates',task,True,'unknown',geometry_role,'unweighted',('a','b') if task=='classification' else ())
    return AuditInput(s)

class CohortTests(unittest.TestCase):
    def report(self,name,count='count',volume='volume',task='regression',coords='shared coordinates'):
        a=sample(name,task);s=replace(a.snapshot,coordinate_system=coords)
        g=GranularEvidence(s.ids,(.3,.3),(1,1),(3,3),count,volume,coords)
        return audit(replace(a,snapshot=s,granules=g),profiles=('leite_2024',))
    def test_same_conventions(self):
        r=compare_jj([self.report('a'),self.report('b')],cohort_id='same task, seed, step');self.assertEqual([x.relative for x in r.rows],[1.,1.]);self.assertEqual(r.signature['task'],'regression')
    def test_count_convention_mismatch(self):
        with self.assertRaises(ValueError):compare_jj([self.report('a'),self.report('b',count='other')],cohort_id='c')
    def test_volume_convention_mismatch(self):
        with self.assertRaises(ValueError):compare_jj([self.report('a'),self.report('b',volume='other')],cohort_id='c')
    def test_coordinate_mismatch(self):
        with self.assertRaises(ValueError):compare_jj([self.report('a'),self.report('b',coords='other')],cohort_id='c')
    def test_task_mismatch(self):
        with self.assertRaises(ValueError):compare_jj([self.report('a'),self.report('b',task='classification')],cohort_id='c')
    def test_missing(self):
        r=compare_jj([self.report('a'),audit(sample('b'),profiles=('leite_2024',))],cohort_id='c');self.assertIsNone(r.denominator);self.assertFalse(r.complete)
    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):compare_jj([self.report('a'),self.report('a')],cohort_id='c')

class ExternalLayouts(unittest.TestCase):
    def test_all_seven_layouts(self):
        for name,(n,fields) in LAYOUTS.items():
            with self.subTest(model=name):
                row=[1.]*n;gs=row_groups(name,row);self.assertEqual(sum(g.count for g in gs),len(fields));self.assertEqual(len(set(g.name for g in gs)),len(fields))
    def test_ePL_matrix_count(self):
        row=[[.1,.2],[[1,0,0],[0,1,0],[0,0,1]],[0.,1.,2.],.1,.9,1.,5.,.8,.7];g=row_groups('ePL',row)
        self.assertEqual(sum(x.count for x in g),17);self.assertEqual(next(x.count for x in g if x.name=='local RLS P'),9)
    def test_empty_history(self):
        row=[.1]*9;row[5]=[];g=row_groups('eMG',row);self.assertEqual(next(x.count for x in g if x.name=='arousal observation history'),0)
    def test_dynamic_dictionary(self):
        row=[1.]*15;row[1]=[[1,2,3],[4,5,6]];row[5]=[1,2,3];g=row_groups('ePL_KRLS_DISCO',row);self.assertEqual(next(x.count for x in g if x.name=='kernel dictionary'),6)
    def test_overloaded_slot_count_once(self):
        g=row_groups('ePL_plus',[1.]*16);self.assertEqual(sum('slot' in x.name for x in g),1)
    def test_wrong_layout(self):
        with self.assertRaises(ValueError):row_groups('ePL',[1.]*10)
    def test_bad_state(self):
        for x in (True,'3',float('nan'),float('inf')):
            with self.subTest(x=x),self.assertRaises(ValueError):numeric_slots(x)
    def test_source_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'eFS.py';p.write_bytes(b'a=1\r\n');h=_git_blob(b'a=1\n');self.assertTrue(check_source(p,h)['match']);self.assertTrue(check_source(p,h)['line_endings_normalized_for_match']);p.write_bytes(b'a=2\n');self.assertFalse(check_source(p,h)['match'])
    def test_cauchy_projection(self):
        ts=(Term(0,'cauchy',(.25,.25)),Term(0,'cauchy',(.75,.25)))
        val,x=partition_min(ts,(0.,1.));self.assertAlmostEqual(val,.5);self.assertAlmostEqual(x,0.)
    def test_cauchy_dense(self):
        ts=tuple(Term(0,'cauchy',(c,w)) for c,w in ((.1,.05),(.4,.13),(.9,.22)))
        v,_=partition_min(ts,(0.,1.));grid=min(max(1/(1+((x/10000-c)/w)**2) for c,w in [t.parameters for t in ts]) for x in range(10001));self.assertLessEqual(v,grid+1e-12);self.assertLess(abs(v-grid),1e-3)
    def test_mixed_family_unknown(self):
        with self.assertRaises(Unavailable):partition_min((Term(0,'cauchy',(.2,.1)),Term(0,'gaussian',(.8,.1))),(0.,1.))
    def test_cauchy_no_fake_jj(self):
        r=audit(sample(family='cauchy'),policy=Policy(epsilon=.135,target_range=1.));self.assertEqual(r.by_id('leite.index').status,Status.UNKNOWN);self.assertIn(r.by_id('partition.completeness').status,(Status.PASS,Status.FAIL));self.assertEqual(r.by_id('rules.distinguishability_eq8').status,Status.UNKNOWN) if any(x.id=='rules.distinguishability_eq8' for x in r.results) else None

class CapabilityTests(unittest.TestCase):
    def caps(self,a):return {c.name:c.state for c in assess_compatibility(a).capabilities}
    def test_missing_not_fail(self):
        c=self.caps(sample());self.assertEqual(c['persistent_ids'],'MISSING_EVIDENCE');self.assertEqual(c['leite_inventory'],'MISSING_EVIDENCE');self.assertEqual(c['class_confidence'],'NOT_APPLICABLE')
    def test_raw_not_confidence(self):self.assertEqual(self.caps(sample(task='classification'))['class_confidence'],'MISSING_EVIDENCE')
    def test_auxiliary(self):self.assertEqual(self.caps(sample(geometry_role='auxiliary'))['native_antecedent_geometry'],'UNSUPPORTED_REPRESENTATION')
    def test_fidelity_mismatch(self):
        a=sample();c=self.caps(replace(a,fidelity=FidelityEvidence((.2,),(.3,),'p','regression')));self.assertEqual(c['prediction_fidelity'],'MISMATCH')
    def test_fidelity_verified(self):
        a=sample();c=self.caps(replace(a,fidelity=FidelityEvidence((.2,),(.2,),'p','regression')));self.assertEqual(c['prediction_fidelity'],'VERIFIED_ON_PROBES')
    def test_simulated_feedback(self):
        a=sample();c=self.caps(replace(a,validations=(ExternalValidation('R1','supported','simulated','source','note'),)));self.assertEqual(c['external_knowledge_validation'],'MISSING_EVIDENCE')
    def test_html_export(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);c=assess_compatibility(sample('<test>'));c.export_html(p/'c.html');c.export_json(p/'c.json');c.export_csv(p/'c.csv');self.assertIn('&lt;test&gt;', (p/'c.html').read_text())
if __name__=='__main__':unittest.main()
