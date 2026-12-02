"""Optional IEFS/HEFS interoperability, explicit geometry and provenance."""
from .schema import (Snapshot,Rule,Term,Consequent,AuditInput,ActivationEvidence,
                     FidelityEvidence,GranularEvidence)
from .criteria import full_gaussian
from .leite import gaussian_2sigma_volume


def gaussian_volume_evidence(snapshot,*,feature_counts,parameter_counts,counting_convention):
    """Explicit 2-sigma *surrogate*, not volume of a weighted or OR activation.
    Counts supplied by caller following their documented state inventory.
    """
    if any(d!=(0.,1.) for d in snapshot.domain):raise ValueError('Normalize geometry first; do not silently rescale models')
    g=full_gaussian(snapshot)
    return GranularEvidence(snapshot.ids,tuple(gaussian_2sigma_volume([t.parameters[1] for t in ts]) for ts in g),tuple(feature_counts),tuple(parameter_counts),counting_convention,'Leite IV-B: untruncated full-dimensional 2-sigma ellipsoid surrogate in normalized coordinates; not native weighted activation alpha-cut',snapshot.coordinate_system)


def from_iefs_base(base,*,domain,model_id,coordinate_system,reference_id=None,X_reference=None,
                   native_predict=None,version='unspecified',evolving=None,persistent_ids=False,
                   weight_semantics=None):
    """Capture the IEFS RuleBase public contract without importing IEFS at module load.
    No automatic declaration of class confidence, shared MF IDs, granule sizes,
    parameter counts or persistent IDs. Optional predictions compared on same X.
    """
    import numpy as np
    from iefs import RuleBase
    if not isinstance(base,RuleBase):raise TypeError('Expected IEFS RuleBase')
    if len(domain)!=base.d:raise ValueError('Domain dimension mismatch')
    rules=[]
    for r in base.rules:
        # Full-covariance projections may not be used as diagonal joint geometry.
        fam='projected_gaussian' if r.covariance is not None else r.family
        ts=tuple(Term(j,fam,(float(r.center[j]),float(r.sigma[j])),weight=float(r.impact[j])) for j in range(base.d))
        if r.kernel is not None:c=Consequent('kernel')
        elif r.affine is not None:c=Consequent('affine',tuple(float(v) for v in r.affine.ravel()))
        elif base.task=='classification':c=Consequent('raw_scores',tuple(float(x) for x in r.consequent))
        else:c=Consequent('scalar',tuple(float(x) for x in r.consequent))
        rules.append(Rule(str(r.id),ts,c,r.connector,r.operator_detail,None if r.covariance is None else tuple(tuple(float(v) for v in row) for row in r.covariance)))
    def scalar(x):return x.item() if hasattr(x,'item') else x
    s=Snapshot(model_id,tuple(rules),tuple(tuple(x) for x in domain),coordinate_system,base.task,evolving,'persistent' if persistent_ids else 'unknown',base.geometry_role,weight_semantics or 'IEFS exported impacts: '+base.impact_semantics,tuple(scalar(x) for x in base.classes) if base.task=='classification' else (),version)
    act=fid=None
    if X_reference is not None:
        if not reference_id:raise ValueError('Name reference data')
        X=base.validate_X(X_reference)
        if any(np.any((X[:,j]<lo)|(X[:,j]>hi)) for j,(lo,hi) in enumerate(s.domain)):raise ValueError('Reference samples outside declared domain')
        raw=base.raw(X)
        norm=base.aggregation_weights(X) if base.normalize and np.all(raw.sum(1)>base.norm_epsilon) else None
        act=ActivationEvidence(s.ids,tuple(tuple(float(v) for v in row) for row in raw),reference_id,'representation',None if norm is None else tuple(tuple(float(v) for v in row) for row in norm))
        if native_predict is not None:
            pred=tuple(scalar(base.explain(x)['prediction']) for x in X)
            n=tuple(scalar(native_predict(x.copy())) for x in X)
            fid=FidelityEvidence(n,pred,reference_id,base.task)
    elif native_predict is not None:raise ValueError('Prediction fidelity needs a reference set')
    return AuditInput(s,activations=act,fidelity=fid)


def capture_iefs(model,*,adapter=None,with_inventory=False,**kwargs):
    """Pass an existing adapter for persistent IDs; HEFS uses its registry bridge."""
    from iefs import ModelAdapter
    ad=ModelAdapter(model) if adapter is None else adapter
    if ad.model is not model:raise ValueError('Adapter belongs to a different model')
    if kwargs.get('persistent_ids') and adapter is None:raise ValueError('Explicit reused adapter required for persistent ID declaration')
    base=ad.snapshot();a=from_iefs_base(base,**kwargs)
    if with_inventory:
        from .inventory import native_inventory
        from dataclasses import replace
        a=replace(a,granules=native_inventory(model,base,a.snapshot).evidence(a.snapshot))
    return a
