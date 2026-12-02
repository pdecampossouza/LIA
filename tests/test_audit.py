import unittest, tempfile, json, csv, math
from dataclasses import replace
from pathlib import Path
from lia import *
from lia.criteria import partition_min,weighted_similarity,consistency_eq31,Unavailable
from lia.engine import CriterionResult


def rule(rid,c=.3,s=.15,w=1.,label=0,kind='confidence',feature=0,identity=True):
    v=(.95,.05) if label==0 else (.05,.95)
    if kind=='class_label':v=(label,)
    return Rule(rid,(Term(feature,'gaussian',(c,s),rid if identity else None,w),),Consequent(kind,v),'AND')

def snap(*rs,name='S',evolving=True,identity='persistent',domain=((0.,1.),),weight_semantics='actual feature weights'):
    return Snapshot(name,rs,domain,'fixed_normalized',evolving=evolving,identity_semantics=identity,weight_semantics=weight_semantics,classes=(0,1),version='test')


def inp(*rs,**kwargs):return AuditInput(snap(*rs),**kwargs)

P=Policy(limits={'rules.overlap':Limit('<=',.8,'synthetic diagnostic protocol'),'rules.consistency':Limit('>=',.8,'synthetic diagnostic protocol')},epsilon=.135,simplicity_tolerance=.02)

class TestAudit(unittest.TestCase):
    def test_all_profiles(self):
        r=audit(inp(rule('a'),rule('b',.7)),policy=P)
        self.assertEqual(len(r.results),len(Registry.default().criteria));self.assertEqual(set(r.profiles),set(PROFILES))
        self.assertEqual(sum(r.statistics['counts'].values()),len(r.results));self.assertEqual(r.statistics['counts']['ERROR'],0)
    def test_no_threshold_measured(self):
        self.assertEqual(audit(snap(rule('a'),rule('b'))).by_id('rules.overlap').status,Status.MEASURED)
    def test_duplicate_detected(self):
        r=audit(snap(rule('a'),rule('b')),policy=P)
        self.assertEqual(r.by_id('rules.overlap').status,Status.FAIL);self.assertEqual(r.by_id('rules.overlap').value,1)
    def test_separated(self):
        r=audit(snap(rule('a',.1,.05),rule('b',.9,.05)),policy=P);self.assertEqual(r.by_id('rules.overlap').status,Status.PASS)
    def test_confidence_conflict(self):
        r=audit(snap(rule('a'),rule('b',label=1)),policy=P);self.assertEqual(r.by_id('rules.consistency').status,Status.FAIL);self.assertLess(r.by_id('rules.consistency').value,.01)
    def test_agreeing_duplicate_not_conflict(self):
        r=audit(snap(rule('a'),rule('b')),policy=P);self.assertEqual(r.by_id('rules.consistency').status,Status.PASS)
    def test_explicit_labels_separate(self):
        r=audit(snap(rule('a',kind='class_label'),rule('b',kind='class_label',label=1)),policy=Policy(limits={'rules.label_conflict':Limit('<=',.8,'test')}));self.assertEqual(r.by_id('rules.consistency').status,Status.UNKNOWN);self.assertEqual(r.by_id('rules.label_conflict').status,Status.FAIL)
    def test_raw_scores_not_confidence(self):
        r=audit(snap(rule('a',kind='raw_scores'),rule('b',kind='raw_scores')),policy=P);self.assertEqual(r.by_id('rules.consistency').status,Status.UNKNOWN)
    def test_partition_gap(self):
        r=audit(snap(rule('a',.1,.05),rule('b',.9,.05)),policy=P);self.assertEqual(r.by_id('partition.completeness').status,Status.FAIL)
    def test_exact_partition_against_dense(self):
        ts=(Term(0,'gaussian',(.15,.16),'a'),Term(0,'gaussian',(.65,.23),'b'),Term(0,'gaussian',(.9,.1),'c'))
        v,x=partition_min(ts,(0,1));dense=min(max(math.exp(-.5*((i/20000-t.parameters[0])/t.parameters[1])**2) for t in ts) for i in range(20001));self.assertLessEqual(v,dense+1e-12);self.assertAlmostEqual(v,dense,places=3);self.assertTrue(0<=x<=1)
    def test_partition_endpoint_gap(self):
        v,x=partition_min((Term(0,'gaussian',(.1,.2)),),(0,1));self.assertEqual(x,1);self.assertAlmostEqual(v,math.exp(-.5*(.9/.2)**2))
    def test_partition_shared_set(self):
        a=rule('a');b=replace(a,id='b');r=audit(snap(a,b));self.assertEqual(r.by_id('structure.memberships').value,1);self.assertEqual(r.by_id('partition.overlap').status,Status.NOT_APPLICABLE)
    def test_unknown_set_identity(self):
        r=audit(snap(rule('a',identity=False),rule('b',identity=False)),policy=P);self.assertEqual(r.by_id('structure.memberships').status,Status.UNKNOWN);self.assertEqual(r.by_id('partition.overlap').status,Status.UNKNOWN)
    def test_single_pair_na(self):
        r=audit(snap(rule('a')),policy=P);self.assertEqual(r.by_id('rules.overlap').status,Status.NOT_APPLICABLE);self.assertEqual(r.by_id('rules.consistency').status,Status.NOT_APPLICABLE)
    def test_support_vs_epsilon(self):
        a=inp(rule('a'),activations=ActivationEvidence(('a',),((.001,),(.9,)),'ref','native'));r=audit(a,policy=P);self.assertEqual(r.by_id('rules.coverage').status,Status.PASS);self.assertEqual(r.by_id('rules.completeness').status,Status.FAIL)
    def test_epsilon_boundary_strict(self):
        r=audit(inp(rule('a'),activations=ActivationEvidence(('a',),((.135,),),'ref')),policy=P);self.assertEqual(r.by_id('rules.completeness').status,Status.FAIL)
    def test_zero_raw_despite_normalization(self):
        r=audit(inp(rule('a'),activations=ActivationEvidence(('a',),((0.,),),'ref',normalized_weights=((1.,),))),policy=P);self.assertEqual(r.by_id('rules.coverage').status,Status.FAIL)
    def test_relevance_requires_normalization(self):
        r=audit(inp(rule('a'),activations=ActivationEvidence(('a',),((.2,),),'ref')));self.assertEqual(r.by_id('rules.relevance').status,Status.UNKNOWN)
    def test_relevance_values(self):
        a=inp(rule('a'),rule('b'),activations=ActivationEvidence(('a','b'),((.2,.3),(.4,.1)),'ref',normalized_weights=((.4,.6),(.8,.2))));r=audit(a);self.assertAlmostEqual(r.by_id('rules.relevance').details['mean_normalized_firing']['a'],.6)
    def test_simplicity_boundary(self):
        a=inp(rule('a'),performance=PerformanceComparison('B',2,.90,.92,'paired','same held-out samples'));r=audit(a,policy=P);self.assertEqual(r.by_id('comparative.simplicity').status,Status.PASS);self.assertEqual(r.by_id('comparative.simplicity').value,.5)
    def test_simplicity_equal_size(self):
        a=inp(rule('a'),performance=PerformanceComparison('B',1,1,.92,'paired','same held-out samples'));self.assertEqual(audit(a,policy=P).by_id('comparative.simplicity').status,Status.FAIL)
    def test_simplicity_loss(self):
        a=inp(rule('a'),performance=PerformanceComparison('B',3,.89,.92,'paired','same held-out samples'));self.assertEqual(audit(a,policy=P).by_id('comparative.simplicity').status,Status.FAIL)
    def test_simplicity_no_evidence(self):
        self.assertEqual(audit(snap(rule('a')),policy=P).by_id('comparative.simplicity').status,Status.UNKNOWN)
    def test_history_birth(self):
        b=snap(rule('a'));c=snap(rule('a'),rule('b'));r=audit(AuditInput(c,history=(TimedSnapshot(1,b),TimedSnapshot(2,c))));self.assertEqual(r.by_id('temporal.expansion').value,1);self.assertEqual(r.by_id('temporal.geometry_change').value,0)
    def test_weight_only(self):
        b=snap(rule('a',w=.2));c=snap(rule('a',w=.8));r=audit(AuditInput(c,history=(TimedSnapshot(1,b),TimedSnapshot(2,c))));self.assertEqual(r.by_id('temporal.geometry_change').value,0);self.assertAlmostEqual(r.by_id('temporal.weighted_change').value,1-math.exp(-.6/3))
    def test_weight_normalization(self):
        a=rule('a',c=2,s=.5,w=.7);b=rule('a',c=4,s=1,w=.7);v,_=weighted_similarity(a,b,((0.,10.),));self.assertAlmostEqual(v,math.exp(-.25/3))
    def test_connector_change_reported(self):
        b=snap(rule('a'));c=snap(replace(rule('a'),connector='OR'));r=audit(AuditInput(c,history=(TimedSnapshot(1,b),TimedSnapshot(2,c))));self.assertTrue(r.by_id('temporal.weighted_change').details['changes'][0]['connector_or_operator_detail_changed'])
    def test_static_temporal_na(self):
        r=audit(snap(rule('a'),evolving=False));self.assertEqual(r.by_id('temporal.expansion').status,Status.NOT_APPLICABLE)
    def test_no_stable_id(self):
        b=snap(rule('a'),identity='unknown');c=snap(rule('b'),identity='unknown');r=audit(AuditInput(c,history=(TimedSnapshot(1,b),TimedSnapshot(2,c))));self.assertEqual(r.by_id('temporal.expansion').status,Status.UNKNOWN)
    def test_fidelity_failure(self):
        a=inp(rule('a'),fidelity=FidelityEvidence((0,1),(0,0),'ref','classification'));r=audit(a);self.assertEqual(r.by_id('rules.extraction_fidelity').status,Status.FAIL);self.assertFalse(r.passed)
    def test_external_simulation_not_evidence(self):
        a=inp(rule('a'),validations=(ExternalValidation('a','supported','simulated','test','fake oracle'),));self.assertEqual(audit(a).by_id('evidence.external').status,Status.UNKNOWN)
    def test_external_coverage_and_contradiction(self):
        a=inp(rule('a'),rule('b'),validations=(ExternalValidation('a','contradicted','document','ref','recorded contradiction'),));r=audit(a).by_id('evidence.external');self.assertEqual(r.status,Status.MEASURED);self.assertEqual(r.value,.5);self.assertEqual(r.details['verdict_counts'],{'contradicted':1})
    def test_mechanism_separate(self):
        a=inp(rule('a'),rule('b'),mechanisms=(MechanismEvidence('rules.overlap','tested','test reference','merge mechanism exists'),));r=audit(a,policy=P).by_id('rules.overlap');self.assertEqual(r.status,Status.FAIL);self.assertEqual(r.mechanism_evidence[0]['level'],'tested')
    def test_leite_explicit_counts(self):
        s=snap(rule('a'),rule('b'));g=gaussian_volume_evidence(s,feature_counts=[1,1],parameter_counts=[4,4],counting_convention='synthetic declared 4 per granule');r=audit(AuditInput(s,granules=g)).by_id('leite.index');self.assertEqual(r.status,Status.MEASURED);self.assertAlmostEqual(r.value,7/24)
    def test_leite_missing_unknown(self):self.assertEqual(audit(snap(rule('a'))).by_id('leite.index').status,Status.UNKNOWN)
    def test_permutation(self):
        rs=(rule('a',.1),rule('b',.7),rule('c',.5));a,b=[audit(snap(*v),policy=P) for v in (rs,rs[::-1])];self.assertEqual([(r.id,r.status,r.value) for r in a.results],[(r.id,r.status,r.value) for r in b.results])
    def test_reject_bad_policy(self):
        with self.assertRaises(ValueError):InterpretabilityAuditor(policy=Policy(limits={'leite.index':Limit('>=',.5,'no universal threshold')}))
    def test_pass_fraction_denominators(self):
        a=audit(snap(rule('a'),rule('b')),policy=P);st=a.statistics;self.assertEqual(st['decided'],st['counts']['PASS']+st['counts']['FAIL']);self.assertLess(st['evidence_fraction_among_applicable'],1);self.assertEqual(st['pass_fraction_among_decided'],st['counts']['PASS']/st['decided'])
    def test_unknown_not_global_pass(self):self.assertIsNone(audit(snap(rule('a')),profiles='leite_2024').passed)
    def test_external_plugin(self):
        class M:pass
        reg=Registry.default();reg.register_adapter(M,lambda _:inp(rule('a')));self.assertEqual(audit(M(),registry=reg).by_id('structure.rules').value,1)
        class Sub(M):pass
        with self.assertRaises(TypeError):audit(Sub(),registry=reg)
    def test_custom_criterion_failure_visible(self):
        def bad(a,p):raise RuntimeError('broken')
        reg=Registry([CriterionSpec('x','custom',('custom',),'user source','1','test','input','fix',bad)]);r=audit(snap(rule('a')),registry=reg,profiles='custom');self.assertEqual(r.by_id('x').status,Status.ERROR);self.assertIsNone(r.passed)
    def test_validation_shapes(self):
        with self.assertRaises(ValueError):inp(rule('a'),activations=ActivationEvidence(('b',),((.2,),),'ref'))
        with self.assertRaises(ValueError):ActivationEvidence(('a',),((-.1,),),'ref')
        with self.assertRaises(ValueError):inp(rule('a'),validations=(ExternalValidation('b','supported','human','ref','notes'),))
    def test_history_reject_coordinate_change(self):
        b=snap(rule('a'));c=snap(rule('a'),domain=((0.,2.),));
        with self.assertRaises(ValueError):AuditInput(c,history=(TimedSnapshot(1,b),TimedSnapshot(2,c)))
    def test_unsupported_geometry_no_pass(self):
        s=replace(snap(rule('a'),rule('b')),geometry_role='auxiliary');r=audit(s,policy=P);self.assertEqual(r.by_id('rules.overlap').status,Status.UNKNOWN)
    def test_consistency_boundary_and_literal(self):
        self.assertEqual(consistency_eq31(0,0),1);self.assertEqual(consistency_eq31(.5,0),0);self.assertAlmostEqual(consistency_eq31(.5,.25),math.exp(-.5));self.assertAlmostEqual(consistency_eq31(.2,.8),math.exp(-.2*(.2/.8-1)**2))
    def test_extreme_consistency(self):
        # A very small antecedent factor moderates the squared ratio.
        a,b=1e-200,1e-320
        self.assertEqual(consistency_eq31(a,b),0.)
        self.assertEqual(consistency_eq31(1e-300,1e-310),1.)
    def test_report_exports(self):
        a=audit(snap(rule('a'),name='<unsafe>'));b=audit(snap(rule('b'),name='B'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a.export_json(p/'a.json');a.export_html(p/'a.html');a.export_csv(p/'a.csv');a.export_latex(p/'a.tex');m=ComparisonMatrix((a,b));m.export_html(p/'m.html');m.export_csv(p/'m.csv');m.export_latex(p/'m.tex');m.export_json(p/'m.json');self.assertEqual(json.loads((p/'a.json').read_text())['model_id'],'<unsafe>');self.assertIn('&lt;unsafe&gt;',(p/'a.html').read_text());self.assertNotIn('<unsafe>',(p/'a.html').read_text());self.assertEqual(len(m.rows()),len(a.results));self.assertIn('&lt;unsafe&gt;',(p/'m.html').read_text())
    def test_pair_source_exact_and_aggregation_choices(self):
        r=audit(snap(rule('a'),rule('b',.4)));self.assertIn('Eq10',r.by_id('rules.overlap').location);self.assertIn('choice',r.by_id('rules.overlap').implementation)

if __name__=='__main__':unittest.main()
