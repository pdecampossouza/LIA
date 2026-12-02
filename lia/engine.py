"""Versioned criterion registry and evidence-aware audit engine."""
from dataclasses import dataclass, field, asdict
from collections import Counter
from enum import Enum
from math import isclose
from itertools import combinations
from typing import Callable, Optional
from types import MappingProxyType
from .schema import AuditInput, Snapshot, number, unit
from .criteria import (Unavailable,NotApplicable,mean,geometry,terms_known,per_feature,
    full_gaussian,pair_geometry,gauss_overlap,partition_min,gaussian,consequent_similarity,
    consistency_eq31,weighted_similarity)
from . import leite

G='Gacto, Alcala & Herrera (2011), doi:10.1016/j.ins.2011.02.021'
L='Lughofer (2013), doi:10.1016/j.ins.2013.07.002'
S='de Campos Souza (2023), doctoral thesis, JKU Linz'
D='Leite et al. (2024), doi:10.1109/FUZZ-IEEE60900.2024.10611937'
PROFILES=('gacto_2011','lughofer_2013','souza_2023','leite_2024')

class Status(str,Enum):
    PASS='PASS';FAIL='FAIL';MEASURED='MEASURED';UNKNOWN='UNKNOWN';NOT_APPLICABLE='NOT_APPLICABLE';ERROR='ERROR'

@dataclass(frozen=True)
class Limit:
    operator: str
    value: float
    origin: str
    def __post_init__(self):
        if self.operator not in ('<=','>=','<','>','=='):raise ValueError('Invalid limit operator')
        object.__setattr__(self,'value',number(self.value,'limit'))
        if not isinstance(self.origin,str) or not self.origin.strip():raise ValueError('Document threshold origin')
    def meets(self,v):
        return {'<=':lambda:v<=self.value,'>=':lambda:v>=self.value,'<':lambda:v<self.value,'>':lambda:v>self.value,'==':lambda:v==self.value}[self.operator]()

@dataclass(frozen=True)
class Policy:
    limits: dict[str,Limit] = field(default_factory=dict)
    epsilon: Optional[float] = None
    simplicity_tolerance: Optional[float] = None
    threshold_origin: str = 'user-defined research protocol'
    target_range: Optional[float] = None
    tnorm: str = 'min'
    def __post_init__(self):
        lim=dict(self.limits)
        if any(not isinstance(v,Limit) for v in lim.values()):raise ValueError('Use Limit objects')
        object.__setattr__(self,'limits',MappingProxyType(lim))
        if self.epsilon is not None:
            if unit(self.epsilon,'epsilon')<=0 or self.epsilon>=1:raise ValueError('Require 0 < epsilon < 1')
        if self.simplicity_tolerance is not None:unit(self.simplicity_tolerance,'simplicity_tolerance')
        if self.target_range is not None and number(self.target_range,'target_range')<=0:raise ValueError('Positive target range required')
        if self.tnorm not in ('min','product'):raise ValueError('Choose min or product')
        if not isinstance(self.threshold_origin,str) or not self.threshold_origin.strip():raise ValueError('Threshold origin required')

@dataclass(frozen=True)
class Measurement:
    value: Optional[float]
    details: dict = field(default_factory=dict)
    scope: str = 'snapshot'
    decision: Optional[bool] = None
    acceptance: Optional[dict] = None

@dataclass(frozen=True)
class CriterionSpec:
    id: str
    title: str
    profiles: tuple[str,...]
    source: str
    location: str
    implementation: str
    requirements: str
    recommendation: str
    evaluate: Callable
    allowed_operator: Optional[str] = None  # only a justified direction; other methods have internal decisions

@dataclass(frozen=True)
class CriterionResult:
    id: str
    title: str
    profiles: tuple[str,...]
    status: Status
    value: Optional[float]
    details: dict
    scope: str
    source: str
    location: str
    implementation: str
    requirements: str
    acceptance: Optional[dict]
    mechanism_evidence: tuple[dict,...]
    recommendation: str
    message: str = ''


def _m(v,**details):return Measurement(v,details)
def _rule_count(a,p):return _m(len(a.snapshot.rules),rule_ids=a.snapshot.ids)
def _conditions(a,p):
    terms_known(a.snapshot)
    lengths={r.id:len(r.terms) for r in a.snapshot.rules}
    return _m(mean(list(lengths.values())),total=sum(lengths.values()),maximum=max(lengths.values()),per_rule=lengths,convention='encoded antecedent terms; not a display cutoff')
def _features(a,p):return _m(len({t.feature for t in terms_known(a.snapshot)}),ambient_dimension=a.snapshot.d,convention='features encoded in antecedents, not a feature-importance test')
def _sets(a,p):
    ts=terms_known(a.snapshot)
    if any(t.set_id is None for t in ts):raise Unavailable(f'Actual shared fuzzy-set IDs required; {len(ts)} encoded occurrences are known')
    return _m(len({(t.feature,t.set_id) for t in ts}),occurrences=len(ts))
def _normalization(a,p):
    ts=geometry(a.snapshot)
    if not ts:raise NotApplicable('No antecedent terms')
    heights=[]
    for r in a.snapshot.rules:
        for t in r.terms:
            if t.family not in ('gaussian','projected_gaussian','cauchy'):raise Unavailable('Analytic normalization covers Gaussian and Cauchy terms/projections')
            c,w=t.parameters;lo,hi=a.snapshot.domain[t.feature];x=min(hi,max(lo,c))
            heights.append((r.id,t.feature,gaussian(x,c,w) if t.family!='cauchy' else 1/(1+((x-c)/w)**2)))
    return _m(min(x[2] for x in heights),minimum_peak=min(x[2] for x in heights),per_occurrence=heights,domain=a.snapshot.domain,convention='bounded-domain peak, not unbounded normality')
def _partition_dist(a,p):
    groups=per_feature(a.snapshot);rows=[]
    if any(t.set_id is None for ts in groups.values() for t in ts):raise Unavailable('Shared fuzzy-set identity unknown; cannot distinguish repeated use from redundant sets')
    for j,ts in groups.items():
        if any(t.family not in ('gaussian','projected_gaussian') for t in ts):raise Unavailable('Gaussian partitions/projections only')
        for t,u in combinations(ts,2):
            rows.append({'feature':j,'sets':[t.set_id,u.set_id],'parameters':[t.parameters,u.parameters],'similarity':gauss_overlap(*t.parameters,*u.parameters)})
    if not rows:raise NotApplicable('No pairs of distinct encoded sets')
    return _m(max(r['similarity'] for r in rows),pairs=rows,convention='Gaussian intersection overlap between distinct set IDs; shared IDs deduplicated')
def _rule_similarity(method):
    def f(a,p):
        s=a.snapshot;r=pair_geometry(s,method)
        vals=[x[2] for x in r]
        return _m(max(vals),mean_distinguishability=1-mean(vals),pairs=[{'rules':[s.ids[i],s.ids[j]],'similarity':v} for i,j,v in r],method=method,scope_note='Unweighted geometry, not native activation similarity')
    return f

def _partition(a,p):
    s=a.snapshot;groups=per_feature(s);res=[]
    for j,ts in sorted(groups.items()):
        m,x=partition_min(ts,s.domain[j]);res.append({'feature':j,'minimum':m,'witness':x})
    if len(groups)!=s.d:raise Unavailable('One or more ambient features lack a projected partition; provide intended partition scope')
    value=min(r['minimum'] for r in res)
    dec=None if p.epsilon is None else value>=p.epsilon
    return Measurement(value,{'features':res,'domain':s.domain,'certificate':'Univariate upper envelope on each bounded feature; not joint coverage'},'projected_partition',dec,None if dec is None else {'operator':'>=','value':p.epsilon,'origin':p.threshold_origin})

def _consistency(a,p):
    s=a.snapshot;method='center_cross' if any(r.covariance is not None for r in s.rules) else 'intersection';pairs=pair_geometry(s,method);out=[]
    for i,j,v in pairs:
        b=consequent_similarity(s.rules[i].consequent,s.rules[j].consequent,target_range=p.target_range,domain=s.domain)
        out.append({'rules':[s.ids[i],s.ids[j]],'antecedent_similarity':v,'consequent_similarity':b,'consistency':consistency_eq31(v,b)})
    return _m(min(r['consistency'] for r in out),mean_consistency=mean([r['consistency'] for r in out]),pairs=out,consequent_semantics=sorted({r.consequent.kind for r in s.rules}),method='Eq31 literal; '+('Eq8-9 joint covariance' if method=='center_cross' else 'Eq10(min) projected')+' antecedent instead of Eq15; min for audit, mean for Eq32 aggregation choice; affine Eq27-29 uses directed normals and range normalization',boundary='Sante=0 ->1; Scons=0 with Sante>0 ->0; both zero ->1')

def _label_conflict(a,p):
    s=a.snapshot
    if s.task!='classification':raise NotApplicable('Crisp classification labels only')
    if any(r.consequent.kind!='class_label' for r in s.rules):raise Unavailable('Explicit class labels required; raw discriminant scores are not class labels')
    pairs=pair_geometry(s,'intersection')
    out=[{'rules':[s.ids[i],s.ids[j]],'overlap':v} for i,j,v in pairs if s.rules[i].consequent.values!=s.rules[j].consequent.values]
    return _m(max((x['overlap'] for x in out),default=0.),contradictory_label_pairs=out,note='Maximum projected overlap among differing crisp class labels; LIA diagnostic, not Eq31')

def _activation(a):
    if not a.activations:raise Unavailable('Supply rule-ID-aligned unnormalized firing matrix on a named reference set')
    return a.activations

def _support(a,p):
    e=_activation(a);m=[max(row) for row in e.raw];bad=[i for i,x in enumerate(m) if x<=0]
    return Measurement(1-len(bad)/len(m),{'minimum_max_firing':min(m),'uncovered_indices':bad,'n':len(m),'reference_id':e.reference_id,'activation_origin':e.origin},'empirical_'+e.origin,not bad,{'operator':'==','value':1.,'origin':'All evaluated rows must have positive raw firing; empirical only'})
def _epsilon(a,p):
    e=_activation(a);m=[max(row) for row in e.raw]
    if p.epsilon is None:return Measurement(min(m),{'n':len(m),'reference_id':e.reference_id,'activation_origin':e.origin,'note':'No epsilon specified'},'empirical_'+e.origin)
    bad=[i for i,v in enumerate(m) if v<=p.epsilon]
    return Measurement(min(m),{'fraction_strictly_above_epsilon':1-len(bad)/len(m),'violating_indices':bad,'n':len(m),'reference_id':e.reference_id,'activation_origin':e.origin},'empirical_'+e.origin,not bad,{'operator':'>','value':p.epsilon,'origin':p.threshold_origin})
def _simultaneous(a,p):
    e=_activation(a)
    if p.epsilon is None:raise Unavailable('Choose an explicit firing threshold (epsilon)')
    counts=[sum(v>p.epsilon for v in row) for row in e.raw]
    return Measurement(mean(counts),{'maximum':max(counts),'fraction_multiple':mean([n>1 for n in counts]),'epsilon':p.epsilon,'threshold_origin':p.threshold_origin,'reference_id':e.reference_id},'empirical_'+e.origin)
def _weights(a,p):
    ts=terms_known(a.snapshot)
    if not ts or any(t.weight is None for t in ts) or a.snapshot.weight_semantics=='unknown':raise Unavailable('Expose actual feature weights and their operator semantics')
    return _m(None,per_rule={r.id:[{'feature':t.feature,'weight':t.weight} for t in r.terms] for r in a.snapshot.rules},semantics=a.snapshot.weight_semantics,note='Stored parameter, not causal/predictive importance')
def _relevance(a,p):
    e=_activation(a)
    if e.normalized_weights is None:raise Unavailable('Eq.57 requires native normalized firing weights; no silent renormalization')
    v=[mean(list(col)) for col in zip(*e.normalized_weights)]
    return Measurement(None,{'mean_normalized_firing':dict(zip(e.rule_ids,v)),'reference_id':e.reference_id,'note':'Not output contribution amplitude'},'empirical_'+e.origin)
def _consequents(a,p):
    kinds={r.consequent.kind for r in a.snapshot.rules}
    if 'unknown' in kinds or 'kernel' in kinds:raise Unavailable('Expose complete local consequent representation')
    return _m(None,per_rule={r.id:{'kind':r.consequent.kind,'values':r.consequent.values} for r in a.snapshot.rules},note='Raw scores not confidence; readable representation not human validation')
def _class_coverage(a,p):
    s=a.snapshot
    if s.task!='classification':raise NotApplicable('Classification-specific output class coverage')
    if not s.classes:raise Unavailable('Declare class vocabulary')
    if any(r.consequent.kind!='class_label' for r in s.rules):raise Unavailable('Requires explicit rule class labels, not argmax of raw neural scores')
    cs={r.consequent.values[0] for r in s.rules};missing=[v for v in s.classes if v not in cs]
    return Measurement(1-len(missing)/len(s.classes),{'missing_classes':missing,'scope_note':'Class representation in consequents, not recall or class-wise predictive coverage'},'snapshot',not missing,{'operator':'==','value':1,'origin':'All declared classes represented by at least one explicit class rule'})
def _simplicity(a,p):
    if a.performance is None:raise Unavailable('Provide matched candidate/reference accuracy, reference rule count and evaluation provenance')
    e=a.performance;n=len(a.snapshot.rules);reduction=1-n/e.reference_rules;diff=e.candidate_accuracy-e.reference_accuracy
    # Compare using a small absolute numerical guard at the boundary, not a new loss tolerance.
    dec=None if p.simplicity_tolerance is None else n<e.reference_rules and (diff>=-p.simplicity_tolerance or isclose(diff,-p.simplicity_tolerance,abs_tol=1e-12,rel_tol=0))
    return Measurement(reduction,{'candidate_rules':n,'reference_rules':e.reference_rules,'candidate_accuracy':e.candidate_accuracy,'reference_accuracy':e.reference_accuracy,'accuracy_difference':diff,'evaluation_id':e.evaluation_id,'reference_model':e.reference_model,'provenance':e.provenance},'paired_benchmark',dec,None if dec is None else {'condition':'candidate_rules < reference_rules AND candidate_accuracy >= reference_accuracy - tolerance','value':p.simplicity_tolerance,'origin':p.threshold_origin,'numeric_atol':1e-12})
def _fidelity(a,p):
    if not a.fidelity:raise Unavailable('Provide paired native/extracted predictions; extraction must not be a surrogate without disclosure')
    e=a.fidelity
    matches=[x==y if e.task=='classification' else isclose(x,y,abs_tol=e.atol,rel_tol=e.rtol) for x,y in zip(e.native,e.extracted)]
    return Measurement(mean(matches),{'n':len(matches),'mismatch_indices':[i for i,m in enumerate(matches) if not m],'reference_id':e.reference_id,'atol':e.atol,'rtol':e.rtol,'note':'Prediction fidelity only on given samples; linguistic comprehensibility untested'},'empirical_fidelity',all(matches),{'operator':'==','value':1,'origin':'Exact class prediction match or documented numerical tolerance'})

def _history(a):
    if a.snapshot.evolving is False:raise NotApplicable('Explicitly static architecture')
    if len(a.history)<2:raise Unavailable('At least two chronological snapshots required')
    if any(h.snapshot.identity_semantics!='persistent' for h in a.history):raise Unavailable('Persistent rule IDs required; no positional matching')
    return a.history

def _expansion(a,p):
    h=_history(a);events=[]
    for before,after in zip(h,h[1:]):
        l,r=set(before.snapshot.ids),set(after.snapshot.ids)
        events.append({'from':before.step,'to':after.step,'born_observed':sorted(r-l),'removed_observed':sorted(l-r),'persistent':sorted(l&r)})
    return Measurement(sum(len(e['born_observed']) for e in events),{'intervals':events,'note':'Net observed changes between captures; not proof of semantic novelty, full event lineage or memory retention'},'sampled_history')
def _temporal(weighted):
    def f(a,p):
        h=_history(a);out=[]
        for b,c in zip(h,h[1:]):
            before,after=b.snapshot,c.snapshot
            if weighted and (before.weight_semantics=='unknown' or before.weight_semantics!=after.weight_semantics):raise Unavailable('Stable declared weight semantics required')
            full_gaussian(before);full_gaussian(after);r={q.id:q for q in before.rules}
            for q in after.rules:
                if q.id not in r:continue
                t=r[q.id]
                if weighted:sim,per=weighted_similarity(t,q,after.domain,p.tnorm)
                else:
                    from math import prod
                    per=[gauss_overlap(*x.parameters,*y.parameters) for x,y in zip(sorted(t.terms,key=lambda x:x.feature),sorted(q.terms,key=lambda x:x.feature))];sim=min(per) if p.tnorm=='min' else prod(per)
                out.append({'rule_id':q.id,'from':b.step,'to':c.step,'change':1-sim,'per_feature_similarity':per,'connector_or_operator_detail_changed':(q.connector,q.operator_detail)!=(t.connector,t.operator_detail)})
        if not out:raise NotApplicable('No persistent rule pair between observed states')
        return Measurement(max(e['change'] for e in out),{'mean_change':mean([e['change'] for e in out]),'changes':out,'tnorm':p.tnorm,'note':'Parameter/geometry change, not proof of harmful change; operator changes reported separately'},'sampled_history')
    return f

def _affine_impact(a,p):
    s=a.snapshot
    if s.task!='regression':raise NotApplicable('Scalar affine regression only')
    if any(r.consequent.kind!='affine' for r in s.rules):raise Unavailable('Affine consequent parameters required')
    h=_history(a)
    if any(y.step-x.step!=1 for x,y in zip(h,h[1:])):raise Unavailable('Eq52 needs one post-update snapshot per observation; sparse captures are insufficient')
    totals={};counts={}
    for item in h:
        for r in item.snapshot.rules:
            if r.consequent.kind!='affine':raise Unavailable('Affine coefficients required throughout interval')
            v=totals.setdefault(r.id,[0.]*s.d);counts[r.id]=counts.get(r.id,0)+1
            for j,w in enumerate(r.consequent.values[1:]):v[j]+=abs(w)
    rows={k:{'sum_absolute_slopes':v,'relative':([x/sum(v) for x in v] if sum(v)>0 else None),'observations_present':counts[k]} for k,v in totals.items()}
    return Measurement(None,{'per_rule':rows,'from_step':h[0].step,'to_step':h[-1].step,'scope_note':'Eq52 sum over observed contiguous post-update states in declared coordinates; not entire lifetime unless history begins with first fitted state; IDs declared persistent'},'contiguous_history')

def _visual(a,p):
    if not a.visual_artifacts:raise Unavailable('Provide references to actual visual artifacts')
    return _m(len(a.visual_artifacts),references=a.visual_artifacts,note='Declared artifact references; not independently verified usability or content')
def _external(a,p):
    real=[v for v in a.validations if v.source_kind!='simulated']
    if not real:raise Unavailable('Independent human, document or prior-knowledge assessments required; simulated feedback is excluded')
    return Measurement(len({x.rule_id for x in real})/len(a.snapshot.rules),{'assessments':[asdict(x) for x in real],'verdict_counts':dict(Counter(x.verdict for x in real)),'excluded_simulated':len(a.validations)-len(real),'note':'Coverage of declared assessments, not proof of correctness or independence; inspect references'},'external_evidence')
def _leite(a,p):
    if not a.granules:raise Unavailable('Provide common-space volumes and explicit per-rule feature/parameter counts; no inference from display')
    s=a.snapshot;g=a.granules
    if any(x!=(0.,1.) for x in s.domain):raise Unavailable('Leite profile requires normalized unit-hypercube coordinates')
    r=leite.evaluate(g.volumes,g.feature_counts,g.parameter_counts,ambient_dimension=s.d,counting_convention=g.counting_convention,volume_convention=g.volume_convention)
    return _m(r.index,**asdict(r),rule_ids=g.rule_ids,volumes=g.volumes,feature_counts=g.feature_counts,parameter_counts=g.parameter_counts,count_breakdown=g.count_breakdown,shared_count_breakdown=g.shared_count_breakdown,inventory_source=g.inventory_source,exclusions=g.exclusions,snapshot_sha256=g.snapshot_sha256)
def _pending(reason):
    def f(a,p):raise Unavailable(reason)
    return f

# Shared IDs across profiles avoid double-counting the same evidence in the union.
def specs():
    g,l,s,d=PROFILES
    def C(id,title,profiles,source,loc,kind,req,rec,fn,direction=None):return CriterionSpec(id,title,profiles,source,loc,kind,req,rec,fn,direction)
    return [
      C('structure.rules','Rule count',(g,),G,'Q1','direct_count','Rule IDs','Evaluate pruning/merging without sacrificing performance.',_rule_count,'<='),
      C('structure.conditions','Mean encoded rule length',(g,l),G+'; '+L,'Q1; Sec.3.2.2','direct_count','Antecedent terms','Inspect relevance and actual removable conditions.',_conditions,'<='),
      C('structure.features','Encoded feature count',(g,),G,'Q2','direct_count','Feature IDs in terms','Investigate feature selection.',_features,'<='),
      C('structure.memberships','Distinct fuzzy-set count',(g,),G,'Q2','direct_count','Actual shared MF identities','Expose MF identity; do not infer equality from proximity.',_sets,'<='),
      C('partition.normalization','Minimum bounded membership peak',(g,),G,'Q4','LIA_operationalization','Gaussian/Cauchy terms + bounded domain','Inspect off-domain centers or domain choice.',_normalization,'>='),
      C('partition.overlap','Maximum fuzzy-set overlap',(g,l,s),L+'; '+G,'Eq10–11 per dimension; Q4; thesis C2','equation_component','Gaussian sets','Review redundant sets; shared sets are not duplicates.',_partition_dist,'<='),
      C('rules.overlap','Maximum projected rule overlap',(l,s),L,'Eq10–11; min aggregation; thesis C2','explicit_aggregation_choice','Full-dimensional diagonal Gaussians','Inspect worst pair, consequent compatibility and native operators.',_rule_similarity('intersection'),'<='),
      C('rules.center_cross','Maximum center-cross similarity',(l,),L,'Eq8–9 diagonal or SPD full covariance','equation_specialization','Full-dimensional Gaussian centers and covariance','Inspect overlap with a spread-sensitive measure.',_rule_similarity('center_cross'),'<='),
      C('rules.kernel','Maximum normalized kernel similarity',(l,),L,'Eq13 + min over dimensions','explicit_aggregation_choice','Gaussian parameters and fixed normalized range','Inspect center and spread discrepancies.',_rule_similarity('kernel'),'<='),
      C('rules.consistency','Worst pair consistency',(g,l,s),L+'; '+G,'Eq31–32; Eq38/25/27–29; thesis C3; Q3','documented_adaptation','Gaussian geometry, true confidence or scalar/affine semantics; fixed target range for regression','Review conflicting rules; do not merge on geometry alone.',_consistency,'>='),
      C('rules.label_conflict','Maximum projected overlap of conflicting labels',(g,l,s),L+'; '+G,'Def3 motivation; Q3; thesis C3','LIA_operationalization','Gaussian geometry + explicit crisp rule labels','Inspect high-overlap conflicting class rules; do not infer labels from raw coefficients.',_label_conflict,'<='),
      C('partition.completeness','Projected epsilon-completeness',(g,l,s),L,'Def4 (homogeneous Gaussian/Cauchy upper envelope); thesis C5; Q4','analytic_specialization','Fixed bounded homogeneous Gaussian/Cauchy partitions','Review witness locations; inspect width or rule expansion.',_partition),
      C('rules.coverage','Empirical positive-firing coverage',(l,s),L,'Sec5; thesis C4','empirical_specialization','Unnormalized firing matrix','Investigate uncovered samples and fallback behavior.',_support),
      C('rules.completeness','Empirical significant firing',(l,s),L,'Def4 rule-level; thesis C5','empirical_specialization','Unnormalized firing + epsilon','Inspect low-activation regions; no global certificate.',_epsilon),
      C('rules.coactivation','Mean simultaneous significant activations',(g,),G,'Q3','LIA_operationalization','Firing matrix + epsilon','Inspect overlapping active rules and output compatibility.',_simultaneous,'<='),
      C('rules.class_coverage','Explicit consequent class coverage',(s,),S,'C4 (output aspect)','LIA_operationalization','Explicit class vocabulary and class consequents','Check classes not represented; distinguish model output behavior.',_class_coverage),
      C('rules.feature_weights','Declared antecedent weights',(l,s),L+'; '+S,'Sec6; thesis C6, Sec5.5','descriptive_evidence','Weights + semantic definition','Expose learned weights and validate predictive relevance separately.',_weights),
      C('rules.relevance','Mean native normalized firing',(l,s),L,'Eq57; thesis C7','equation_specialization','Native normalized weights','Investigate utility and predictive contributions before pruning.',_relevance),
      C('rules.consequents','Local consequent representation',(l,s),L+'; '+S,'Sec8; thesis C7','descriptive_evidence','Typed local outputs','Document coefficients, labels and uncertainty explicitly.',_consequents),
      C('rules.extraction_fidelity','Extracted prediction fidelity',(g,s),S+'; '+G,'C8, Sec5.4; Q3 transparency evidence','LIA_operationalization','Paired native/extracted predictions','Correct adapter mismatch; score and linguistic fidelity need further evidence.',_fidelity),
      C('comparative.simplicity','Simplicity with accuracy tolerance',(l,s),S+'; '+L,'Eq5.1 (parentheses clarified); Eq3 antecedent','documented_adaptation','Matched accuracy evidence and tolerance','Compare models on same observations and predefined loss tolerance.',_simplicity),
      C('temporal.expansion','Observed rule births',(l,s),S+'; '+L,'C9; Sec5.7; Sec9','LIA_operationalization','Chronological snapshots with persistent IDs','Record full birth/death/split/merge lineage and validate novelty.',_expansion),
      C('temporal.geometry_change','Worst observed geometric change',(s,),S,'Eq5.2–5.5','equation_specialization','Persistent IDs and Gaussian states','Review changed rules at the identified steps.',_temporal(False),'<='),
      C('temporal.weighted_change','Worst observed weighted Gaussian change',(s,),S,'Eq5.6–5.9, N=1 per dimension, Eq5.5','documented_adaptation','One Gaussian per feature, aligned weights and IDs','Inspect weight changes even when Gaussian centers do not move.',_temporal(True),'<='),
      C('temporal.affine_impact','Cumulative local consequent slopes',(l,),L,'Eq52; Sec6','equation_specialization','Contiguous persistent affine snapshots in fixed coordinates','Inspect local feature contributions; do not treat coefficients as causal effects.',_affine_impact),
      C('evidence.visual','Visual evidence references',(s,l),S+'; '+L,'C10; Sec5.8','descriptive_evidence','Visual artifact references','Generate membership, rules and temporal figures; test usability.',_visual),
      C('evidence.external','External knowledge-validation coverage',(s,),S,'C11; Sec5.9','LIA_operationalization','Actual independent assessments','Request qualified experts/documents; record contradictions.',_external),
      C('leite.index','Balanced-volume interpretability index',(d,),D,'Eq1–13','published_kernel','Normalized volumes and explicit local counts','Compare only equivalent geometry/count conventions; inspect coverage too.',_leite),
      C('partition.complementarity','Partition complementarity',(g,),G,'Q4','pending','Declared linguistic partition semantics','Provide intended partition semantics and validated measure.',_pending('No audited complementarity implementation yet')),
      C('rules.cointension','Cointension with intended semantics',(g,),G,'Q3','pending','Independent intended semantic reference','Provide intended knowledge and a validated evaluation protocol.',_pending('No audited cointension implementation yet')),
      C('partition.relative','Relative semantic partition measures',(g,),G,'Q4','pending','Specific metric and reference partition','Select a literature-defined reference measure.',_pending('No audited relative semantic measure yet')),
    ]

class Registry:
    def __init__(self,criteria=()):self.criteria={};self.adapters={};[self.register(c) for c in criteria]
    def register(self,spec):
        if not isinstance(spec,CriterionSpec) or not spec.id or spec.id in self.criteria:raise ValueError('Duplicate/invalid criterion')
        if not spec.profiles or not callable(spec.evaluate):raise ValueError('Profile and evaluator required')
        self.criteria[spec.id]=spec
    def register_adapter(self,model_type,adapter):
        if not isinstance(model_type,type) or model_type in self.adapters or not callable(adapter):raise ValueError('Duplicate/invalid adapter')
        self.adapters[model_type]=adapter
    @classmethod
    def default(cls):return cls(specs())
    def resolve(self,obj):
        if isinstance(obj,AuditInput):return obj
        if isinstance(obj,Snapshot):return AuditInput(obj)
        if type(obj) not in self.adapters:raise TypeError('No exact-type adapter registered; supply AuditInput or register a plugin')
        res=self.adapters[type(obj)](obj)
        if not isinstance(res,AuditInput):raise TypeError('Adapter must return AuditInput')
        return res

class InterpretabilityAuditor:
    def __init__(self,profiles=PROFILES,policy=None,registry=None):
        self.profiles=(profiles,) if isinstance(profiles,str) else tuple(dict.fromkeys(profiles))
        self.registry=registry if registry is not None else Registry.default();self.policy=policy if policy is not None else Policy()
        allowed={p for c in self.registry.criteria.values() for p in c.profiles}
        if not self.profiles or set(self.profiles)-allowed:raise ValueError('Unknown/empty profiles')
        selected={c.id:c for c in self.registry.criteria.values() if set(c.profiles)&set(self.profiles)}
        for id,limit in self.policy.limits.items():
            if id not in selected:raise ValueError(f'Limit for unselected/unknown criterion {id}')
            if selected[id].allowed_operator!=limit.operator:raise ValueError(f'Unsupported limit direction for {id}; expected {selected[id].allowed_operator}')
    def evaluate(self,model):
        from .report import AuditReport
        a=self.registry.resolve(model);p=self.policy;out=[]
        for c in self.registry.criteria.values():
            profiles=tuple(q for q in c.profiles if q in self.profiles)
            if not profiles:continue
            v=None;details={};scope='not_evaluated';acceptance=None;message='';status=Status.UNKNOWN
            try:
                m=c.evaluate(a,p)
                if not isinstance(m,Measurement):raise TypeError('Criterion must return Measurement')
                v=None if m.value is None else number(m.value,'criterion value');details=m.details;scope=m.scope;acceptance=m.acceptance
                if m.decision is not None:status=Status.PASS if m.decision else Status.FAIL
                elif c.id in p.limits:
                    limit=p.limits[c.id]
                    if v is None:raise Unavailable('Scalar value unavailable for configured limit')
                    acceptance=asdict(limit);status=Status.PASS if limit.meets(v) else Status.FAIL
                else:status=Status.MEASURED
            except Unavailable as e:status=Status.UNKNOWN;message=str(e)
            except NotApplicable as e:status=Status.NOT_APPLICABLE;message=str(e)
            except Exception as e:status=Status.ERROR;message=f'{type(e).__name__}: {e}'
            out.append(CriterionResult(c.id,c.title,profiles,status,v,details,scope,c.source,c.location,c.implementation,c.requirements,acceptance,tuple(asdict(x) for x in a.mechanisms if x.criterion_id==c.id),c.recommendation,message))
        return AuditReport(a.snapshot.model_id,a.snapshot.version,a.snapshot.coordinate_system,a.snapshot.domain,self.profiles,tuple(out),task=a.snapshot.task)


def audit(model,*,profiles=PROFILES,policy=None,registry=None):return InterpretabilityAuditor(profiles,policy,registry).evaluate(model)
