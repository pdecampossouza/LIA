"""Architecture-neutral, immutable audit inputs. No fitted model is modified."""
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real, Integral
from typing import Optional, Tuple


def number(x, name='value'):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(float(x)):
        raise ValueError(f'{name} must be finite real')
    return float(x)


def unit(x, name='value'):
    x = number(x, name)
    if not 0 <= x <= 1:
        raise ValueError(f'{name} must be in [0,1]')
    return x


def positive_int(x, name='count', allow_zero=False):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < (0 if allow_zero else 1):
        raise ValueError(f'Invalid {name}')
    return int(x)


def nonblank(x, name):
    if not isinstance(x,str) or not x.strip():
        raise ValueError(f'{name} required')
    return x

@dataclass(frozen=True)
class Term:
    feature: int
    family: str
    parameters: tuple[float,...]
    set_id: Optional[str] = None  # actual shared identity, not an inferred semantic label
    weight: Optional[float] = None
    label: Optional[str] = None
    def __post_init__(self):
        object.__setattr__(self,'feature',positive_int(self.feature,'feature',True))
        nonblank(self.family,'family')
        p=tuple(number(x,'membership parameter') for x in self.parameters)
        if self.family in ('gaussian','projected_gaussian','cauchy') and (len(p)!=2 or p[1]<=0):
            raise ValueError('Gaussian/Cauchy requires center and positive width')
        if self.family=='triangular' and (len(p)!=3 or not p[0]<=p[1]<=p[2] or p[0]==p[2]):
            raise ValueError('Triangular requires ordered non-degenerate a,b,c')
        if self.family=='trapezoidal' and (len(p)!=4 or tuple(sorted(p))!=p or p[0]==p[-1]):
            raise ValueError('Trapezoidal requires ordered non-degenerate a,b,c,d')
        object.__setattr__(self,'parameters',p)
        if self.set_id is not None:nonblank(self.set_id,'set_id')
        if self.weight is not None:object.__setattr__(self,'weight',unit(self.weight,'weight'))

@dataclass(frozen=True)
class Consequent:
    kind: str  # class_label, confidence, raw_scores, scalar, affine, kernel, unknown
    values: tuple = ()
    def __post_init__(self):
        if self.kind not in ('class_label','confidence','raw_scores','scalar','affine','kernel','unknown'):
            raise ValueError('Unknown consequent kind')
        v=tuple(self.values)
        if self.kind=='class_label':
            if len(v)!=1 or not isinstance(v[0],(str,int,float)) or (isinstance(v[0],float) and not isfinite(v[0])):
                raise ValueError('One explicit finite class label required')
        elif self.kind in ('confidence','raw_scores','scalar','affine'):
            v=tuple((unit if self.kind=='confidence' else number)(x,'consequent') for x in v)
            if not v or (self.kind=='scalar' and len(v)!=1):raise ValueError('Invalid consequent vector')
        elif v:raise ValueError('Unknown/kernel consequent requires no scalar placeholder')
        object.__setattr__(self,'values',v)

@dataclass(frozen=True)
class Rule:
    id: str
    terms: Optional[tuple[Term,...]] = None
    consequent: Consequent = field(default_factory=lambda:Consequent('unknown'))
    connector: str = 'unknown'
    operator_detail: str = ''
    covariance: Optional[tuple[tuple[float,...],...]] = None
    def __post_init__(self):
        nonblank(self.id,'rule id');nonblank(self.connector,'connector')
        if not isinstance(self.consequent,Consequent):raise TypeError('Expected Consequent')
        if self.terms is not None:
            t=tuple(self.terms)
            if not all(isinstance(x,Term) for x in t):raise TypeError('Expected Term')
            object.__setattr__(self,'terms',t)
        if self.covariance is not None:
            from .inventory import cholesky
            cov=tuple(tuple(number(v,'covariance') for v in row) for row in self.covariance)
            cholesky(cov)
            object.__setattr__(self,'covariance',cov)

@dataclass(frozen=True)
class Snapshot:
    model_id: str
    rules: tuple[Rule,...]
    domain: tuple[tuple[float,float],...]  # one pair per feature; fixed coordinates
    coordinate_system: str
    task: str = 'classification'
    evolving: Optional[bool] = None
    identity_semantics: str = 'unknown'  # persistent, snapshot, unknown
    geometry_role: str = 'antecedent'  # auxiliary not audited as antecedent
    weight_semantics: str = 'unknown'
    classes: tuple = ()
    version: str = 'unspecified'
    def __post_init__(self):
        for k in ('model_id','coordinate_system','version'):nonblank(getattr(self,k),k)
        if self.task not in ('classification','regression','other'):raise ValueError('Invalid task')
        if self.identity_semantics not in ('persistent','snapshot','unknown'):raise ValueError('Invalid identity semantics')
        if self.geometry_role not in ('antecedent','auxiliary','unknown'):raise ValueError('Invalid geometry role')
        if self.evolving is not None and type(self.evolving) is not bool:raise ValueError('evolving must be bool or None')
        rs=tuple(self.rules)
        if not rs or any(not isinstance(r,Rule) for r in rs) or len({r.id for r in rs})!=len(rs):raise ValueError('Nonempty unique rules required')
        dom=tuple(tuple(number(v,'domain endpoint') for v in x) for x in self.domain)
        if not dom or any(len(x)!=2 or x[0]>=x[1] for x in dom):raise ValueError('Finite increasing feature domains required')
        known={}
        for r in rs:
            for t in r.terms or ():
                if t.feature>=len(dom):raise ValueError('Term feature outside domain')
                if t.set_id is not None:
                    key=(t.feature,t.set_id);value=(t.family,t.parameters,t.label)
                    if key in known and known[key]!=value:raise ValueError('Shared fuzzy-set ID has inconsistent definition')
                    known[key]=value
        cs=tuple(self.classes)
        if len(set(cs))!=len(cs):raise ValueError('Duplicate classes')
        for r in rs:
            if r.covariance is not None:
                ts=sorted(r.terms or (),key=lambda t:t.feature)
                if len(r.covariance)!=len(dom) or [t.feature for t in ts]!=list(range(len(dom))) or any(t.family!='projected_gaussian' or len(t.parameters)!=2 or t.parameters[1]<=0 or abs(r.covariance[j][j]-t.parameters[1]**2)>1e-10*max(1e-300,abs(r.covariance[j][j])) for j,t in enumerate(ts)):
                    raise ValueError('Full covariance requires one matching projected Gaussian term per dimension')
            c=r.consequent
            if c.kind=='affine' and (self.task!='regression' or len(c.values)!=len(dom)+1):raise ValueError('Scalar affine regression needs intercept plus one slope per feature')
            if c.kind in ('class_label','confidence','raw_scores') and self.task!='classification':raise ValueError('Class consequent on nonclassification task')
            if c.kind in ('confidence','raw_scores') and (not cs or len(c.values)!=len(cs)):raise ValueError('Declare class order for score/confidence vectors')
            if c.kind=='class_label' and cs and c.values[0] not in cs:raise ValueError('Undeclared class label')
        object.__setattr__(self,'rules',rs);object.__setattr__(self,'domain',dom);object.__setattr__(self,'classes',cs)
    @property
    def d(self):return len(self.domain)
    @property
    def ids(self):return tuple(r.id for r in self.rules)

def snapshot_fingerprint(snapshot):
    from dataclasses import asdict
    import hashlib,json
    v=asdict(snapshot);v['rules']=sorted(v['rules'],key=lambda x:x['id'])
    return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class ActivationEvidence:
    rule_ids: tuple[str,...]
    raw: tuple[tuple[float,...],...]
    reference_id: str
    origin: str = 'representation'  # native, representation
    normalized_weights: Optional[tuple[tuple[float,...],...]] = None
    def __post_init__(self):
        ids=tuple(self.rule_ids);nonblank(self.reference_id,'reference_id')
        if not ids or len(ids)!=len(set(ids)) or self.origin not in ('native','representation'):raise ValueError('Invalid activation provenance')
        def matrix(rows):
            m=tuple(tuple(unit(v,'activation') for v in row) for row in rows)
            if not m or any(len(row)!=len(ids) for row in m):raise ValueError('Activation shape mismatch')
            return m
        m=matrix(self.raw);object.__setattr__(self,'rule_ids',ids);object.__setattr__(self,'raw',m)
        if self.normalized_weights is not None:
            w=matrix(self.normalized_weights)
            if len(w)!=len(m) or any(abs(sum(row)-1)>1e-8 for row in w):raise ValueError('Expected normalized firing weights, no zero-sum rows')
            object.__setattr__(self,'normalized_weights',w)

@dataclass(frozen=True)
class PerformanceComparison:
    """Paired score evidence. Both scores use the same held-out/prequential evaluation ID."""
    reference_model: str
    reference_rules: int
    candidate_accuracy: float
    reference_accuracy: float
    evaluation_id: str
    provenance: str
    metric: str = 'accuracy'
    def __post_init__(self):
        for k in ('reference_model','evaluation_id','provenance','metric'):nonblank(getattr(self,k),k)
        if self.metric!='accuracy':raise ValueError('Thesis Eq.5.1 requires accuracy; alternative metrics need their own criterion')
        object.__setattr__(self,'reference_rules',positive_int(self.reference_rules,'reference_rules'))
        for k in ('candidate_accuracy','reference_accuracy'):object.__setattr__(self,k,unit(getattr(self,k),k))

@dataclass(frozen=True)
class FidelityEvidence:
    native: tuple
    extracted: tuple
    reference_id: str
    task: str
    atol: float = 1e-9
    rtol: float = 1e-9
    def __post_init__(self):
        a,b=tuple(self.native),tuple(self.extracted)
        nonblank(self.reference_id,'reference_id')
        if not a or len(a)!=len(b) or self.task not in ('classification','regression'):raise ValueError('Matched prediction evidence required')
        if self.task=='regression':a,b=tuple(number(x) for x in a),tuple(number(x) for x in b)
        elif any(not isinstance(v,(str,int,float)) or isinstance(v,float) and not isfinite(v) for v in a+b):raise ValueError('Scalar finite labels required')
        for k in ('atol','rtol'):
            v=number(getattr(self,k),k)
            if v<0:raise ValueError('Negative tolerance')
            object.__setattr__(self,k,v)
        object.__setattr__(self,'native',a);object.__setattr__(self,'extracted',b)

@dataclass(frozen=True)
class GranularEvidence:
    rule_ids: tuple[str,...]
    volumes: tuple[float,...]
    feature_counts: tuple[int,...]
    parameter_counts: tuple[int,...]
    counting_convention: str
    volume_convention: str
    coordinate_system: str
    count_breakdown: tuple = ()  # per-rule (name, count, source) tuples
    shared_count_breakdown: tuple = ()
    exclusions: tuple[str,...] = ()
    inventory_source: str = 'explicit caller input'
    snapshot_sha256: Optional[str] = None
    # Volume and count validation is done by the published Leite kernel.
    def __post_init__(self):
        for k in ('rule_ids','volumes','feature_counts','parameter_counts'):object.__setattr__(self,k,tuple(getattr(self,k)))
        for k in ('counting_convention','volume_convention','coordinate_system'):nonblank(getattr(self,k),k)
        if len(set(self.rule_ids))!=len(self.rule_ids):raise ValueError('Duplicate granular IDs')
        if any(len(getattr(self,k))!=len(self.rule_ids) for k in ('volumes','feature_counts','parameter_counts')):raise ValueError('Granular evidence shape mismatch')
        def groups(xs):
            rows=tuple((nonblank(n,'group'),positive_int(c,'count',True),nonblank(p,'provenance')) for n,c,p in xs)
            if len({r[0] for r in rows})!=len(rows):raise ValueError('Duplicate group names')
            return rows
        b=tuple(groups(x) for x in self.count_breakdown)
        if b and (len(b)!=len(self.rule_ids) or any(sum(g[1] for g in x)!=c for x,c in zip(b,self.parameter_counts))):raise ValueError('Parameter count does not match breakdown')
        object.__setattr__(self,'count_breakdown',b);object.__setattr__(self,'shared_count_breakdown',groups(self.shared_count_breakdown))
        object.__setattr__(self,'exclusions',tuple(nonblank(x,'exclusion') for x in self.exclusions));nonblank(self.inventory_source,'inventory source')
        if self.snapshot_sha256 is not None and (len(self.snapshot_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.snapshot_sha256)):raise ValueError('Invalid snapshot fingerprint')

@dataclass(frozen=True)
class TimedSnapshot:
    step: int
    snapshot: Snapshot
    def __post_init__(self):
        object.__setattr__(self,'step',positive_int(self.step,'step',True))
        if not isinstance(self.snapshot,Snapshot):raise TypeError('Expected Snapshot')

@dataclass(frozen=True)
class MechanismEvidence:
    criterion_id: str
    level: str  # declared, inspected, tested, absent_verified
    reference: str
    notes: str
    def __post_init__(self):
        for k in ('criterion_id','reference','notes'):nonblank(getattr(self,k),k)
        if self.level not in ('declared','inspected','tested','absent_verified'):raise ValueError('Invalid evidence level')

@dataclass(frozen=True)
class ExternalValidation:
    rule_id: str
    verdict: str  # supported, contradicted, uncertain
    source_kind: str  # human, document, prior_knowledge, simulated
    reference: str
    notes: str
    def __post_init__(self):
        for k in ('rule_id','reference','notes'):nonblank(getattr(self,k),k)
        if self.verdict not in ('supported','contradicted','uncertain') or self.source_kind not in ('human','document','prior_knowledge','simulated'):raise ValueError('Invalid external evidence')

@dataclass(frozen=True)
class AuditInput:
    snapshot: Snapshot
    activations: Optional[ActivationEvidence] = None
    performance: Optional[PerformanceComparison] = None
    fidelity: Optional[FidelityEvidence] = None
    granules: Optional[GranularEvidence] = None
    history: tuple[TimedSnapshot,...] = ()  # include final snapshot
    mechanisms: tuple[MechanismEvidence,...] = ()
    validations: tuple[ExternalValidation,...] = ()
    visual_artifacts: tuple[str,...] = ()
    def __post_init__(self):
        s=self.snapshot
        if not isinstance(s,Snapshot):raise TypeError('Expected Snapshot')
        for k,t in [('activations',ActivationEvidence),('performance',PerformanceComparison),('fidelity',FidelityEvidence),('granules',GranularEvidence)]:
            v=getattr(self,k)
            if v is not None and not isinstance(v,t):raise TypeError(f'Invalid {k}')
        if self.activations and self.activations.rule_ids!=s.ids:raise ValueError('Activation IDs/order mismatch')
        if self.fidelity and self.fidelity.task!=s.task:raise ValueError('Fidelity task mismatch')
        if self.granules and (self.granules.rule_ids!=s.ids or self.granules.coordinate_system!=s.coordinate_system):raise ValueError('Granular geometry/IDs mismatch')
        if self.granules and self.granules.snapshot_sha256 is not None and self.granules.snapshot_sha256!=snapshot_fingerprint(s):raise ValueError('Stale granular evidence for a different snapshot')
        h=tuple(self.history)
        if h:
            if any(not isinstance(t,TimedSnapshot) for t in h):raise TypeError('Expected TimedSnapshot')
            if any(a.step>=b.step for a,b in zip(h,h[1:])):raise ValueError('History must be strictly chronological')
            if any((t.snapshot.model_id,t.snapshot.domain,t.snapshot.coordinate_system,t.snapshot.version,t.snapshot.task,t.snapshot.classes)!=(s.model_id,s.domain,s.coordinate_system,s.version,s.task,s.classes) for t in h):raise ValueError('Incomparable history coordinates/model/task')
            if h[-1].snapshot!=s:raise ValueError('History must end at audited snapshot')
        object.__setattr__(self,'history',h)
        for k,t in [('mechanisms',MechanismEvidence),('validations',ExternalValidation)]:
            v=tuple(getattr(self,k))
            if any(not isinstance(x,t) for x in v):raise TypeError(f'Invalid {k}')
            object.__setattr__(self,k,v)
        if any(v.rule_id not in s.ids for v in self.validations):raise ValueError('Validation references unknown rule')
        va=tuple(nonblank(x,'visual artifact') for x in self.visual_artifacts)
        object.__setattr__(self,'visual_artifacts',va)
