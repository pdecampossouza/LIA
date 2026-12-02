"""Selective source-grounded math; explicit adaptations, no universal cutoffs."""
from math import exp, fsum, isclose, prod, log, isfinite, hypot, acos, pi
from itertools import combinations
from .schema import unit

class Unavailable(Exception):pass
class NotApplicable(Exception):pass

def mean(x):return fsum(x)/len(x)

def gaussian(x,c,s):return exp(-.5*((x-c)/s)**2)

def gauss_overlap(c,s,d,t):
    # max intersection membership (between centers); equal-center limit 1.
    return exp(-.5*((c-d)/(s+t))**2)

def partition_min(terms, domain):
    """Exact min of max of homogeneous unit-height Gaussian or Cauchy sets on a bounded interval.
    Between endpoints and all pairwise intersections a single unimodal function
    is uppermost, so no additional interior minimum is possible.
    """
    if not terms:raise Unavailable('No fuzzy sets for this feature')
    families={t.family for t in terms}
    if families <= {'gaussian','projected_gaussian'}: membership=gaussian
    elif families=={'cauchy'}: membership=lambda x,c,w: 1/(1+((x-c)/w)**2)
    else:raise Unavailable('Analytic certificate requires homogeneous Gaussian projections or Cauchy sets')
    lo,hi=domain; points=[lo,hi]
    for a,b in combinations(terms,2):
        c,s=a.parameters;d,t=b.parameters
        x=(c*t+d*s)/(s+t)
        if lo<=x<=hi:points.append(x)
        if t!=s:
            x=(c*t-d*s)/(t-s)
            if lo<=x<=hi:points.append(x)
    # Also return a reproducible witness of the minimum.
    return min((max(membership(x,*t.parameters) for t in terms),x) for x in points)

def terms_known(s):
    if any(r.terms is None for r in s.rules):raise Unavailable('Adapter must expose antecedent terms')
    return [t for r in s.rules for t in r.terms]

def geometry(s):
    if s.geometry_role!='antecedent':raise Unavailable('Geometry is auxiliary or undeclared, not native antecedent geometry')
    return terms_known(s)

def per_feature(s):
    ts=geometry(s);out={}
    for t in ts:out.setdefault(t.feature,[]).append(t)
    # Use distinct IDs when actual IDs exist; otherwise retain occurrences and label the caveat.
    for j,part in out.items():
        known={};unknown=[]
        for t in part:
            if t.set_id is None:unknown.append(t)
            else:known[t.set_id]=t
        out[j]=list(known.values())+unknown
    if not out:raise NotApplicable('No antecedent terms')
    return out

def full_gaussian(s):
    geometry(s);out=[]
    for r in s.rules:
        ts=sorted(r.terms,key=lambda t:t.feature)
        if len(ts)!=s.d or [t.feature for t in ts]!=list(range(s.d)) or any(t.family!='gaussian' for t in ts):
            raise Unavailable('Requires one diagonal Gaussian term per ambient feature in every rule')
        out.append(ts)
    return out

def pair_geometry(s,method):
    if len(s.rules)<2:raise NotApplicable('No distinct rule pairs')
    if method=='center_cross' and any(r.covariance is not None for r in s.rules):
        from .inventory import center_cross_full
        geometry(s); g=[]
        for r in s.rules:
            ts=sorted(r.terms,key=lambda t:t.feature)
            if [t.feature for t in ts]!=list(range(s.d)) or any(t.family not in ('gaussian','projected_gaussian') for t in ts):raise Unavailable('Full-dimensional Gaussian centers/covariances required')
            if r.covariance is None and any(t.family!='gaussian' for t in ts):raise Unavailable('Projected sets need explicit joint covariance')
            c=tuple(t.parameters[0] for t in ts);cov=r.covariance or tuple(tuple(t.parameters[1]**2 if j==k else 0. for k in range(s.d)) for j,t in enumerate(ts));g.append((c,cov))
        return [(i,j,center_cross_full(*g[i],*g[j])) for i,j in combinations(range(len(g)),2)]
    g=full_gaussian(s);pairs=[]
    for i,j in combinations(range(len(g)),2):
        vals=[]
        for k,(a,b) in enumerate(zip(g[i],g[j])):
            c,u=a.parameters;d,v=b.parameters
            if method=='intersection':vals.append(gauss_overlap(c,u,d,v))
            elif method=='kernel':
                lo,hi=s.domain[k];w=hi-lo;dc=(c-d)/w;u,v=u/w,v/w
                vals.append(.5*(exp(-dc*dc/(u*u+v*v))+exp(-dc*dc-(u-v)**2)))
            elif method=='center_cross':vals.append(-.25*((c-d)/u)**2-.25*((c-d)/v)**2)
            else:raise ValueError('Unknown similarity method')
        pairs.append((i,j,exp(fsum(vals)) if method=='center_cross' else min(vals)))
    return pairs

def affine_similarity(a,b,domain,target_range):
    """Eq.27-29, opposite directed normals per text. Range-normalized x,y.
    Eq.27 typography is ambiguous (absolute bars vs prose); use signed dot
    product following the stated 180-degree criterion. Eq.29 clipped at zero.
    """
    if target_range is None or target_range<=0:raise Unavailable('Supply a fixed positive target range')
    if domain is None or len(a)!=len(b) or len(a)!=len(domain)+1:raise Unavailable('Aligned scalar affine intercept and slopes required')
    def norm(v):
        w=[x*(hi-lo)/target_range for x,(lo,hi) in zip(v[1:],domain)]
        z=w+[-1.];mag=hypot(*z)
        return tuple(x/mag for x in z),(v[0]+fsum(x*lo for x,(lo,hi) in zip(v[1:],domain)))/target_range
    u,i=norm(a);v,j=norm(b)
    cos=-fsum(x*y for x,y in zip(u,v));angle=1. if u==v else acos(max(-1.,min(1.,cos)))/pi
    return min(angle,max(0.,1-abs(i-j)))

def consequent_similarity(a,b,*,target_range=None,domain=None):
    if a.kind!=b.kind:raise Unavailable('Consequent semantics differ')
    if a.kind=='confidence':
        if len(a.values)!=len(b.values):raise Unavailable('Different confidence dimensions')
        return 1-mean([abs(x-y) for x,y in zip(a.values,b.values)])
    if a.kind=='affine':return affine_similarity(a.values,b.values,domain,target_range)
    if a.kind=='scalar':
        if target_range is None:raise Unavailable('Supply fixed positive target range for scalar consequents')
        return max(0.,1-abs(a.values[0]-b.values[0])/target_range)
    raise Unavailable('Requires genuine confidence vectors or scalar/affine consequents; crisp labels use the separate label-conflict audit; raw scores are not confidences')

def consistency_eq31(sante,scons):
    a,b=unit(sante),unit(scons)
    if a==0:return 1.
    if b==0:return 0.
    r=a/b-1
    if r==0:return 1.
    # Compute in log space: a tiny antecedent similarity can moderate a huge ratio.
    lr=log(abs(r)) if isfinite(r) else log(a)-log(b)
    q=log(a)+2*lr
    return 0. if q>7. else exp(-exp(q))

def weighted_similarity(a,b,domain,tnorm='min'):
    """Souza thesis 5.6-5.9, one antecedent per feature (N=1), common scaled axes.
    A selected t-norm implements Eq.5.5. Not a native firing-function similarity.
    """
    ta,tb=sorted(a.terms or (),key=lambda t:t.feature),sorted(b.terms or (),key=lambda t:t.feature)
    if len(ta)!=len(domain) or len(tb)!=len(domain):raise Unavailable('Need one antecedent per ambient dimension')
    if [t.feature for t in ta]!=list(range(len(domain))) or [t.feature for t in tb]!=list(range(len(domain))):raise Unavailable('Incomplete feature alignment')
    values=[]
    for x,y,(lo,hi) in zip(ta,tb,domain):
        if x.family!='gaussian' or y.family!='gaussian' or x.weight is None or y.weight is None:raise Unavailable('Weighted Gaussian parameters required')
        c,s=x.parameters;d,t=y.parameters
        values.append(exp(-(abs(c-d)/(hi-lo)+abs(s-t)/(hi-lo)+abs(x.weight-y.weight))/3))
    return (min(values) if tnorm=='min' else prod(values)),values
