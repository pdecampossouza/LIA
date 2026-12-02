"""Explicit, auditable Leite (2024) input inventories.
No fuzzy operator is inferred from the shape of the membership functions.
The original scalar kernel remains unchanged. This module is a LIA convention.
"""
from dataclasses import dataclass, asdict
from math import isfinite, sqrt, fsum
from .schema import positive_int, nonblank, number, GranularEvidence, snapshot_fingerprint
from .leite import rectangle_volume, ellipsoid_volume, gaussian_2sigma_volume

@dataclass(frozen=True)
class CountGroup:
    name: str
    count: int
    provenance: str
    def __post_init__(self):
        nonblank(self.name,'group name');nonblank(self.provenance,'provenance')
        object.__setattr__(self,'count',positive_int(self.count,'count',True))

@dataclass(frozen=True)
class GranuleInventory:
    rule_id: str
    features: tuple[int,...]
    volume: float
    groups: tuple[CountGroup,...]
    def __post_init__(self):
        nonblank(self.rule_id,'rule id')
        fs=tuple(positive_int(v,'feature',True) for v in self.features)
        if not fs or len(set(fs))!=len(fs):raise ValueError('Unique encoded features required')
        object.__setattr__(self,'features',fs)
        v=number(self.volume,'volume')
        if v<0:raise ValueError('Negative volume')
        object.__setattr__(self,'volume',v)
        gs=tuple(self.groups)
        if any(not isinstance(g,CountGroup) for g in gs) or len({g.name for g in gs})!=len(gs) or sum(g.count for g in gs)<1:raise ValueError('Unique nonempty local inventory required')
        object.__setattr__(self,'groups',gs)
    @property
    def parameter_count(self):return sum(g.count for g in self.groups)

@dataclass(frozen=True)
class ParameterInventory:
    rows: tuple[GranuleInventory,...]
    counting_convention: str
    volume_convention: str
    coordinate_system: str
    shared_groups: tuple[CountGroup,...]=()
    exclusions: tuple[str,...]=()
    source: str='user supplied inventory'
    snapshot_sha256: str|None=None
    def __post_init__(self):
        for k in ('counting_convention','volume_convention','coordinate_system','source'):nonblank(getattr(self,k),k)
        for k in ('rows','shared_groups','exclusions'):object.__setattr__(self,k,tuple(getattr(self,k)))
        if not self.rows or any(not isinstance(x,GranuleInventory) for x in self.rows) or len({r.rule_id for r in self.rows})!=len(self.rows):raise ValueError('Unique nonempty granules required')
        if any(not isinstance(g,CountGroup) for g in self.shared_groups):raise TypeError('Expected CountGroup')
        for x in self.exclusions:nonblank(x,'exclusion')
    def evidence(self,snapshot):
        if self.snapshot_sha256 is not None and self.snapshot_sha256!=snapshot_fingerprint(snapshot):raise ValueError('Stale inventory for a different snapshot')
        if snapshot.geometry_role!='antecedent':raise ValueError('Expected antecedent geometry')
        if self.coordinate_system!=snapshot.coordinate_system or any(d!=(0.,1.) for d in snapshot.domain):raise ValueError('Common normalized geometry required')
        byid={r.rule_id:r for r in self.rows}
        if set(byid)!=set(snapshot.ids):raise ValueError('Inventory must match audited rule IDs')
        rows=[byid[x] for x in snapshot.ids]
        if any(max(r.features)>=snapshot.d for r in rows):raise ValueError('Feature outside ambient dimension')
        # If encoded terms are present, verify their feature support rather than guessing.
        for r,q in zip(rows,snapshot.rules):
            if q.terms is not None and set(r.features)!={t.feature for t in q.terms}:raise ValueError('Feature inventory disagrees with encoded terms')
        return GranularEvidence(snapshot.ids,tuple(r.volume for r in rows),tuple(len(r.features) for r in rows),tuple(r.parameter_count for r in rows),self.counting_convention,self.volume_convention,self.coordinate_system,tuple(tuple((g.name,g.count,g.provenance) for g in r.groups) for r in rows),tuple((g.name,g.count,g.provenance) for g in self.shared_groups),self.exclusions,self.source,self.snapshot_sha256)
    def to_dict(self):
        return {**asdict(self),'local_counts':{r.rule_id:r.parameter_count for r in self.rows},'total_local_slots':sum(r.parameter_count for r in self.rows),'shared_slots_reported':sum(g.count for g in self.shared_groups)}


def cholesky(cov):
    """Strict SPD matrix, with finite elements and symmetry check. Stdlib only."""
    a=tuple(tuple(number(v,'covariance') for v in row) for row in cov);n=len(a)
    if n==0 or any(len(r)!=n for r in a):raise ValueError('Square covariance required')
    if any(abs(a[i][j]-a[j][i])>1e-12*max(1e-300,abs(a[i][j]),abs(a[j][i])) for i in range(n) for j in range(i)):raise ValueError('Symmetric covariance required')
    l=[[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            v=a[i][j]-fsum(l[i][k]*l[j][k] for k in range(j))
            if i==j:
                if v<=0 or not isfinite(v):raise ValueError('Positive definite covariance required')
                l[i][j]=sqrt(v)
            else:l[i][j]=v/l[j][j]
    return tuple(tuple(r) for r in l)


def covariance_ellipsoid_volume(covariance,radius=2.):
    """Eq.12 via det(Sigma)^1/2, in common normalized coordinates.
    No clipping. radius=2 is the paper's finite 2-sigma convention, not joint 95% mass.
    Cholesky diagonal product equals product of principal standard deviations.
    """
    r=number(radius,'radius')
    if r<=0:raise ValueError('Positive radius required')
    l=cholesky(covariance)
    return ellipsoid_volume([r*row[i] for i,row in enumerate(l)])


def mahalanobis_squared(x,c,cov):
    l=cholesky(cov);n=len(l)
    if len(x)!=n or len(c)!=n:raise ValueError('Covariance dimension mismatch')
    z=[]
    for i,row in enumerate(l):z.append((x[i]-c[i]-fsum(row[k]*z[k] for k in range(i)))/row[i])
    return fsum(v*v for v in z)


def center_cross_full(c1,cov1,c2,cov2):
    """Lughofer Eq.8-9, arbitrary SPD multivariate Gaussian."""
    from math import exp
    return exp(-.25*(mahalanobis_squared(c2,c1,cov1)+mahalanobis_squared(c1,c2,cov2)))


def native_inventory(model,base,snapshot):
    """Inspected IEFS/HEFS reconstructions. Explicit local-state convention.
    Only exact supported classes; fail closed on unknown layout. No mutation.
    Global RLS covariance, bias, shared weights and underlying unassigned SODA
    planes are excluded from local counts and disclosed separately. The inventory
    is not a full memory footprint nor a unique canonical reading of Eq.3.
    """
    import numpy as np
    from iefs.models import IEFNN, ENFSUni0, EFNNNullUni, ESODAFNN, EFNNAct
    import iefs
    t=type(model);d=base.d;rs=base.rules
    if t.__module__.startswith("hefs."):
        import hefs
        from hefs import EFNNGen, EFNCU, EFNCExp
    else:EFNNGen=EFNCU=EFNCExp=None
    if t not in (IEFNN,ENFSUni0,EFNNNullUni,ESODAFNN,EFNNAct,EFNNGen,EFNCU,EFNCExp):raise TypeError('No inspected inventory for this exact model type')
    version=hefs.__version__ if t in (EFNNGen,EFNCU,EFNCExp) else iefs.__version__
    if (t in (EFNNGen,EFNCU,EFNCExp) and version!='0.1.0a3') or (t not in (EFNNGen,EFNCU,EFNCExp) and version not in ('0.3.0a1','0.3.0a2')):raise ValueError('Unreviewed native model version')
    if snapshot.ids!=tuple(str(r.id) for r in rs) or snapshot.d!=d or base.geometry_role!='antecedent' or snapshot.geometry_role!='antecedent':raise ValueError('Snapshot / base mismatch')
    if any(q!=(0.,1.) for q in snapshot.domain):raise ValueError('Fixed normalized unit-hypercube required')
    def group(name,value,path):
        a=np.asarray(value)
        if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or a.size<1:raise ValueError('Expected finite numeric state: '+path)
        return CountGroup(name,int(a.size),path)
    def fields(obj,names,path):return [group(k,getattr(obj,k),path+'.'+k) for k in names]
    shared=[];rows=[];exclusions=['Identifiers, categorical connector choices, booleans, configuration, event logs and RNG state excluded; only numeric parameter slots counted.','Coupled RLS matrices and global statistics are not assigned to a single rule. Shared entries listed separately are not included in theta.','Derived views are not counted twice; displayed [-s,+s] is one native scalar coefficient.','All encoded antecedent dimensions counted even when an impact is zero; no display-threshold feature selection.','2-sigma ellipsoid is an untruncated geometric surrogate, not native activation volume for weighted/nonconjunctive rules.']
    if t is IEFNN:
        natives=list(model.rules);coef=model.V;shared+=fields(model,['weights','P'],'model')
        ids=[str(r.id) for r in natives];names=['center','var','support','utility'];offset=0
    elif t is ENFSUni0:
        natives=list(model.rules);coef=model.W;shared+=fields(model,['P'],'model')
        # Adapter IDs are not native fields. Verify exact order against frozen centers/spreads below.
        ids=list(snapshot.ids);names=['center','sigma','support','w','g1','g2','z','class_counts'];offset=1
    elif t is EFNNAct:
        natives=list(model.clouds);coef=model.W;shared+=fields(model,['weights','P'],'model');ids=[str(r.id) for r in natives];names=['center','m2','n','prior_sigma','deployed_center','deployed_sigma'];offset=1
    elif t in (EFNNNullUni,ESODAFNN):
        natives=None;ids=[str(i) for i in (model.soda.ids if t is EFNNNullUni else model.ids)];offset=1
        if t is EFNNNullUni:
            coef=model.rwls.V;shared+=fields(model.rwls,['Q'],'model.rwls')+fields(model.relevance,['w'],'model.relevance')
            if list(map(str,model.rwls.ids))!=ids:raise ValueError('RWLS ID mismatch')
        else:
            coef=model.rls.v;shared+=fields(model.rls,['Q'],'model.rls')
            if list(map(str,model.rls.ids))!=ids:raise ValueError('ESODA coefficient ID mismatch')
        shared.append(CountGroup('SODA plane numeric pool',sum(2+2*d for q in model.soda.planes),'model.soda.planes: n, center, m2, density; not one-to-one with deployed rules'))
        exclusions.append('SODA cached deployed center/sigma/support counted once locally. Underlying DA planes may support multiple or no deployed rules and are not allocated to theta.')
    else:
        natives=list(model.all_rules);coef=model.rls.v;offset=1;ids=[str(q.id) for q in natives]
        names=['center','sigma','weights','support','counts','uncertainty_sum','m2'];shared+=fields(model.rls,['P'],'model.rls')
        if list(model.rls.ids)!=['bias',*ids]:raise ValueError('HEFS coefficient ID mismatch')
        if t is EFNCExp:
            shared.append(CountGroup('SODA plane numeric pool',sum(2+2*d for q in model.soda.planes),'model.soda.planes: n, center, m2, density; not allocated locally'))
        exclusions.append('Fixed coefficient dictionary mirrors the native consequent and is counted once; local per-rule stored moment/counter slots are counted even when frozen.')
    if ids!=list(snapshot.ids) or len(coef)!=len(rs)+offset or (natives is not None and len(natives)!=len(rs)):raise ValueError('Native rule / coefficient alignment failure')
    if offset:shared.append(group('global bias',coef[0],'native output row 0'))
    for i,(r,q) in enumerate(zip(rs,snapshot.rules)):
        if any(z.family!='gaussian' for z in q.terms) or r.covariance is not None:raise ValueError('This native inventory expects diagonal Gaussian rules')
        if t in (EFNNNullUni,ESODAFNN):
            j=model.soda.ids.index(int(r.id));center=model.soda.centers[j];sigma=model.soda.sigmas[j]
            gs=[group('center',center,'model.soda.centers'),group('sigma',sigma,'model.soda.sigmas'),group('support',model.soda.support[j],'model.soda.support')]
            if t is ESODAFNN:
                w,g=model._params([int(r.id)])
                gs.append(group('generated effective weights',w[0],'model._params(rule_id); seed-generated, counted as effective local parameters'))
                if model.neuron in ('UNI','NULL'):gs.append(group('generated operator parameter',g[0],'model._params(rule_id); used by UNI/NULL'))
        else:
            z=natives[i];gs=fields(z,names,'native rule')
            center=z.deployed_center if t is EFNNAct else z.center
            sigma=(np.sqrt(z.var) if t is IEFNN else (z.deployed_sigma if t is EFNNAct else (np.full(d,z.sigma) if t is ENFSUni0 else z.sigma)))
        np.testing.assert_allclose(center,r.center,rtol=0,atol=1e-12);np.testing.assert_allclose(sigma,r.sigma,rtol=0,atol=1e-12)
        # Match the true consequent representation. Signed scores are duplicated views.
        row=np.asarray(coef[i+offset]);expected=np.array([-float(row),float(row)]) if row.ndim==0 else row
        np.testing.assert_allclose(expected,r.consequent,rtol=0,atol=1e-12)
        gs.append(group('native consequent',row,'native output coefficient row'))
        rows.append(GranuleInventory(q.id,tuple(range(d)),gaussian_2sigma_volume(r.sigma),tuple(gs)))
    return ParameterInventory(tuple(rows),'LIA local-state-v1: rule-specific numeric slots (incl. local counters/moments and effective generated weights); global/coupled state not allocated. Not total model parameters.', 'Leite IV-B: untruncated 2-sigma diagonal ellipsoid surrogate in common normalized input coordinates; not native fuzzy activation region',snapshot.coordinate_system,tuple(shared),tuple(exclusions),f'{t.__module__}.{t.__name__} {version}; inspected reconstruction layout',snapshot_fingerprint(snapshot))


def gaussian_inventory(snapshot,groups_by_rule,*,counting_convention,shared_groups=(),exclusions=(),source='explicit caller inventory'):
    """Use explicit local counts and full-dimensional 2-sigma geometry.
    Diagonal Gaussian or projected terms with full covariance. Mixed diagonal/SPD
    allowed only in one normalized ambient space and same ellipsoid convention.
    """
    if set(groups_by_rule)!=set(snapshot.ids):raise ValueError('Group IDs must match snapshot')
    if snapshot.geometry_role!='antecedent' or any(q!=(0.,1.) for q in snapshot.domain):raise ValueError('Normalized antecedent geometry required')
    rows=[]
    for r in snapshot.rules:
        ts=sorted(r.terms or (),key=lambda t:t.feature)
        if [t.feature for t in ts]!=list(range(snapshot.d)):raise ValueError('Full-dimensional antecedents required; missing dimensions cannot be guessed')
        if r.covariance is not None:v=covariance_ellipsoid_volume(r.covariance)
        elif all(t.family=='gaussian' for t in ts):v=gaussian_2sigma_volume([t.parameters[1] for t in ts])
        else:raise ValueError('Unsupported geometry; supply explicit volume convention and counts')
        rows.append(GranuleInventory(r.id,tuple(range(snapshot.d)),v,tuple(groups_by_rule[r.id])))
    return ParameterInventory(tuple(rows),counting_convention,'Leite IV-B: untruncated 2-sigma ellipsoidal geometry in common normalized coordinates; not a native activation certificate',snapshot.coordinate_system,tuple(shared_groups),tuple(exclusions),source,snapshot_fingerprint(snapshot))
