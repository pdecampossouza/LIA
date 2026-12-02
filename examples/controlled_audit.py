"""Deterministic perturbations, not empirical claims about human comprehension."""
from dataclasses import replace
from pathlib import Path
import os
import itertools, json, math
from lia import *

OUT=Path(os.environ.get('LIA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'results'))/'controlled_audit'
POLICY=Policy(limits={
    'rules.overlap':Limit('<=',.80,'Synthetic diagnostic protocol; illustrative not universal'),
    'rules.consistency':Limit('>=',.80,'Synthetic diagnostic protocol; illustrative not universal'),
    'structure.rules':Limit('<=',3,'Synthetic diagnostic protocol; illustrative not universal'),
    'temporal.weighted_change':Limit('<=',.10,'Synthetic diagnostic protocol; illustrative not universal'),
},epsilon=.135,simplicity_tolerance=.02,threshold_origin='Predeclared synthetic protocol; epsilon uses thesis example')

def rule(rid,c,w=1.,sigma=.20,conf=(.9,.1)):
    return Rule(rid,(Term(0,'gaussian',(c,sigma),rid,w),),Consequent('confidence',conf),'AND','one antecedent')

def snapshot(name,rs):return Snapshot(name,tuple(rs),((0.,1.),),'unit interval, fixed',classes=(0,1),evolving=True,identity_semantics='persistent',weight_semantics='Synthetic multiplicative impact',version='controlled 1')

def build(name,rs,previous=None,with_granules=True):
    s=snapshot(name,rs)
    x=[i/100 for i in range(101)]
    raw=tuple(tuple(math.exp(-.5*((v-r.terms[0].parameters[0])/r.terms[0].parameters[1])**2)*r.terms[0].weight for r in rs) for v in x)
    # Deliberately explicit synthetic rule-local parameter inventory: center,
    # width, impact, and two confidence values = 5, no other stored state.
    g=gaussian_volume_evidence(s,feature_counts=[1]*len(rs),parameter_counts=[5]*len(rs),counting_convention='Synthetic: center, width, impact, 2 explicit confidence parameters; no other local state') if with_granules else None
    h=() if previous is None else (TimedSnapshot(0,snapshot(name,previous)),TimedSnapshot(1,s))
    return AuditInput(s,activations=ActivationEvidence(s.ids,raw,'uniform 101-point grid','native'),granules=g,history=h)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    base=[rule('R1',.16),rule('R2',.50),rule('R3',.84,conf=(.1,.9))]
    # Use the same widths across translations; equality of II is intentional.
    cases={
        'reference':build('reference',base),
        'redundancy':build('redundancy',[base[0],replace(base[1],terms=(Term(0,'gaussian',(.16,.20),'R2',1.),)),base[2]]),
        'conflicting_consequents':build('conflicting_consequents',[base[0],rule('R2',.16,conf=(.1,.9)),base[2]]),
        'coverage_gap':build('coverage_gap',[rule('R1',.05,sigma=.05),rule('R2',.1,sigma=.05),rule('R3',.15,sigma=.05)]),
        'extra_rule':build('extra_rule',base+[rule('R4',.5)]),
        'weights_only':build('weights_only',[rule('R1',.16,w=.4),*base[1:]],previous=base),
        'rule_birth':build('rule_birth',base+[rule('R4',.95)],previous=base),
        'permuted':build('permuted',base[::-1]),
        'missing_evidence':AuditInput(snapshot('missing_evidence',base)),
    }
    reports={k:audit(v,policy=POLICY) for k,v in cases.items()}
    # Known outcomes. Reference is not presumed universally interpretable.
    checks=[
        ('duplicate overlap',reports['redundancy'].by_id('rules.overlap').status is Status.FAIL),
        ('contradictory consequents',reports['conflicting_consequents'].by_id('rules.consistency').status is Status.FAIL),
        ('projected coverage gap',reports['coverage_gap'].by_id('partition.completeness').status is Status.FAIL),
        ('empirical coverage gap',reports['coverage_gap'].by_id('rules.completeness').status is Status.FAIL),
        ('excess rules',reports['extra_rule'].by_id('structure.rules').status is Status.FAIL),
        ('weight-only geometry unchanged',reports['weights_only'].by_id('temporal.geometry_change').value==0),
        ('weight-only sensitivity',reports['weights_only'].by_id('temporal.weighted_change').status is Status.FAIL),
        ('observed birth',reports['rule_birth'].by_id('temporal.expansion').value==1),
        ('equal-volume redundancy unchanged II',math.isclose(reports['reference'].by_id('leite.index').value,reports['redundancy'].by_id('leite.index').value)),
        ('rule order invariance',all(r.status==reports['permuted'].by_id(r.id).status and (r.value==reports['permuted'].by_id(r.id).value or (r.value is not None and reports['permuted'].by_id(r.id).value is not None and math.isclose(r.value,reports['permuted'].by_id(r.id).value,abs_tol=1e-12))) for r in reports['reference'].results)),
        ('absence of activation evidence',reports['missing_evidence'].by_id('rules.coverage').status is Status.UNKNOWN),
        ('absence of volume evidence',reports['missing_evidence'].by_id('leite.index').status is Status.UNKNOWN),
    ]
    for key,r in reports.items():
        assert r.statistics['counts']['ERROR']==0,(key,r.summary(print_output=False))
        r.export_html(OUT/(key+'.html'));r.export_json(OUT/(key+'.json'))
    matrix=ComparisonMatrix(tuple(reports.values()));matrix.export_html(OUT/'comparison.html');matrix.export_csv(OUT/'comparison.csv');matrix.export_json(OUT/'comparison.json');matrix.export_latex(OUT/'comparison.tex')
    ref=reports['reference'];ref.export_csv(OUT/'reference.csv');ref.export_latex(OUT/'reference.tex')
    summary={'protocol':'synthetic, deterministic perturbation checks, no human subjects','checks':[{'check':k,'passed':bool(v)} for k,v in checks], 'cases':{k:{'statistics':r.statistics,'metrics':{id:{'value':r.by_id(id).value,'status':r.by_id(id).status.value} for id in ('rules.overlap','rules.consistency','partition.completeness','rules.completeness','temporal.geometry_change','temporal.weighted_change','leite.index')} } for k,r in reports.items()}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    for k,v in checks:print(('PASS' if v else 'FAIL')+' '+k)
    assert all(v for k,v in checks),'A perturbation expectation failed'
    print(f'{len(checks)}/{len(checks)} diagnostic checks; {len(reports)} cases; reports in {OUT}')
    return summary
if __name__=='__main__':run()
