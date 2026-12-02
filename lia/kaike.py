"""Source-audited adapter for Alves' evolvingfuzzysystems 0.1.5.
Uses the IEFS 0.3.0a2 routing bridge and checks native inference on supplied
probes. Importing the adapter does not import or patch the upstream package.
"""
from dataclasses import dataclass,asdict,replace
from importlib.metadata import version
from pathlib import Path
import hashlib,inspect,copy,pickle
from math import isfinite
from numbers import Real
from .inventory import CountGroup,gaussian_inventory
from .schema import ActivationEvidence,FidelityEvidence
from .adapters import from_iefs_base
from .compatibility import assess_compatibility

UPSTREAM_VERSION='0.1.5'
SOURCE_REPO='https://github.com/kaikerochaalves/evolvingfuzzysystems'
SOURCE_BLOBS={'eFS.py':'d236ca0aa4f6aafa899375a15965a4511918a54a','classification.py':'8031d1cfa6f1effe888d2bc08e485b2fda2706c8'}
# Exact list layouts from NewRule and prediction methods in inspected source.
# Group name, zero-based field index. Transient last-input firing/compatibility
# fields are excluded; stored adaptation state and local RLS matrices are counted.
LAYOUTS={
 'ePL':(9,((0,'center'),(1,'local RLS P'),(2,'affine coefficients'),(3,'arousal'),(5,'creation step'),(6,'observations'))),
 'ePL_plus':(16,((0,'center'),(1,'local RLS P'),(2,'affine coefficients'),(3,'arousal'),(5,'creation step'),(6,'observations'),(8,'sum lambda'),(9,'utility'),(10,'stored sigma'),(11,'support / compatibility slot'),(12,'product-space reference z'),(13,'diff z'),(14,'local scatter'))),
 'eMG':(9,((0,'center'),(1,'arousal'),(3,'observations'),(4,'stored covariance'),(5,'arousal observation history'),(6,'affine coefficients'),(7,'local RLS Q'))),
 'eTS':(9,((0,'product-space center Z'),(1,'input center X'),(2,'local RLS P'),(3,'affine coefficients'),(4,'potential'),(5,'creation step'),(6,'observations'))),
 'Simpl_eTS':(9,((0,'product-space center Z'),(1,'input center X'),(2,'local RLS P'),(3,'affine coefficients'),(4,'scatter'),(5,'creation step'),(6,'observations'))),
 'exTS':(13,((0,'product-space center Z'),(1,'input center X'),(2,'local RLS P'),(3,'affine coefficients'),(4,'potential'),(5,'creation step'),(6,'observations'),(10,'deployed radius'),(11,'sigma statistic'),(12,'increment center'))),
 'ePL_KRLS_DISCO':(15,((0,'center'),(1,'kernel dictionary'),(2,'nu'),(3,'local KRLS P'),(4,'local KRLS Q'),(5,'kernel coefficients'),(6,'arousal'),(7,'utility'),(8,'sum lambda'),(9,'observations'),(10,'creation step'),(12,'old center'))),
}
SUPPORTED=('ENFS_Uni0',*LAYOUTS)
COUNT_CONVENTION='LIA external local-state-v1: rule-specific stored numeric slots, including local adaptation matrices and statistics; exclude transient last-input activation caches and global configuration/shared state; not independent degrees of freedom or memory footprint'
LIMITATIONS={
 'ENFS_Uni0':('Actual forward path is weighted mean (orneuron), not the commented-out uninullneuron. Stored random weights are not learned feature importance. g1/g2/z are stored but inactive in that forward path.','Global coupled RLS P and bias are not local counts. Raw class scores are not confidences.'),
 'ePL':('Global configured sigma is not a separate stored parameter per rule. Local RLS P is counted.',),
 'ePL_plus':('Source updates slot 11 in compatibility and support code. Count the slot once; its overloaded semantics require upstream clarification. Stored sigma and scatter may include output-space entries; volumes use only deployed input widths.','Use IEFS explicit in-memory compatibility repair before training; uncorrected evolve may skip a singleton batch.'),
 'eMG':('Count the full stored covariance and local Q, not only independent symmetric degrees of freedom. Stored binary arousal history is counted as local state; only the last w observations affect the binomial calculation.','If the native covariance is not SPD, reject the geometry rather than regularizing it silently.'),
 'eTS':('Stored product-space and input-space centers are counted as native state used in different operations; the output coordinate is not an input feature. Global alpha defines Gaussian width.',),
 'exTS':('Stored product-space and input-space centers, deployed radius, scatter statistic and increment are separately counted; the prediction width is slot 10, not slot 11.',),
 'Simpl_eTS':('Native product Cauchy has no finite Gaussian standard deviation. Do not assign a 2-sigma Gaussian ellipsoid or a comparable JJ until a documented geometry convention is supplied.',),
 'ePL_KRLS_DISCO':('Gaussian training geometry is auxiliary; actual prediction chooses a distance/correlation compatibility winner and evaluates a kernel consequent. Do not substitute normalized TS or use auxiliary Gaussian volume as native granule geometry.','Dictionary and local KRLS matrices are inventoried, but the current LIA schema lacks a full kernel consequent audit and an agreed routing-region volume.'),
}


def _git_blob(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def check_source(path,expected):
    data=Path(path).read_bytes();lf=data.replace(b'\r\n',b'\n');crlf=lf.replace(b'\n',b'\r\n')
    sha=_git_blob(data)
    return {'path':str(path),'sha256':hashlib.sha256(data).hexdigest(),'git_blob':sha,'expected_blob':expected,'match':expected in {_git_blob(v) for v in (data,lf,crlf)},'line_endings_normalized_for_match':sha!=expected and expected in {_git_blob(lf),_git_blob(crlf)}}


def numeric_slots(x):
    """Count actual finite stored numeric slots; empty arrays count zero.
    Array-to-list is used only for validation; no guessed dimensions.
    """
    if hasattr(x,'tolist'):x=x.tolist()
    if isinstance(x,(tuple,list)):return sum(numeric_slots(v) for v in x)
    if isinstance(x,bool) or not isinstance(x,Real) or not isfinite(float(x)):raise ValueError('Nonfinite or nonnumeric local state')
    return 1


def row_groups(kind,row):
    if kind not in LAYOUTS:raise ValueError('Unknown audited row layout')
    n,fields=LAYOUTS[kind]
    if len(row)!=n:raise ValueError(f'{kind}: expected {n} native row fields, got {len(row)}')
    return tuple(CountGroup(name,numeric_slots(row[i]),f'evolvingfuzzysystems {UPSTREAM_VERSION}: parameters_list[row][{i}]') for i,name in fields)


def _types():
    import evolvingfuzzysystems.eFS as efs
    from evolvingfuzzysystems.classification import ENFS_Uni0
    return {'ENFS_Uni0':ENFS_Uni0,**{name:getattr(efs,name) for name in LAYOUTS}}


def require_reviewed_model(model):
    import iefs
    if iefs.__version__!='0.3.0a2':raise ValueError('Public IEFS 0.3.0a2 required for this bridge')
    if version('evolvingfuzzysystems')!=UPSTREAM_VERSION:raise ValueError('Unreviewed upstream distribution version')
    name=type(model).__name__
    if _types().get(name) is not type(model):raise TypeError('Expected exact supported upstream class; subclasses need a new adapter')
    expected=SOURCE_BLOBS['classification.py' if name=='ENFS_Uni0' else 'eFS.py']
    check=check_source(inspect.getsourcefile(type(model)),expected)
    if not check['match']:raise ValueError(f'Unreviewed upstream source blob {check["git_blob"]}; expected {expected}. Inspect distribution before extending adapter.')
    return name,check


def _inventory(model,base,snapshot,kind):
    """Native layout and representation alignment checks, with explicit counts."""
    import numpy as np
    if snapshot.ids!=tuple(str(r.id) for r in base.rules):raise ValueError('Rule ID mismatch')
    shared=[];groups={};notes=list(LIMITATIONS[kind])
    if kind=='ENFS_Uni0':
        if len(model.rules)!=len(base.rules) or len(model.W)!=len(base.rules)+1:raise ValueError('Classifier rule / coefficient mismatch')
        for i,(r,b) in enumerate(zip(model.rules,base.rules)):
            np.testing.assert_allclose(r.center,b.center,rtol=0,atol=1e-12)
            np.testing.assert_allclose(np.full(base.d,max(float(r.sigma),1e-6)),b.sigma,rtol=0,atol=1e-12)
            np.testing.assert_allclose(r.w,b.impact,rtol=0,atol=1e-12);np.testing.assert_allclose(model.W[i+1],b.consequent,rtol=0,atol=1e-12)
            names=('center','sigma','support','w','g1','g2','z','class_counts')
            groups[str(b.id)]=tuple(CountGroup(k,numeric_slots(getattr(r,k)),f'Uni0Rule.{k}') for k in names)+(CountGroup('native output coefficients',numeric_slots(model.W[i+1]),'model.W[rule+1]'),)
        for k in ('P','global_mean','global_X','K'):
            x=getattr(model,k,None)
            if x is not None:shared.append(CountGroup(k,numeric_slots(x),f'model.{k}'))
        shared.append(CountGroup('global bias',numeric_slots(model.W[0]),'model.W[0]'))
    else:
        if len(model.parameters_list)!=len(base.rules):raise ValueError('Rule row count mismatch')
        for row,b in zip(model.parameters_list,base.rules):
            gs=row_groups(kind,row);idx=1 if kind in ('eTS','exTS','Simpl_eTS') else 0
            np.testing.assert_allclose(np.asarray(row[idx]).ravel(),b.center,atol=1e-12,rtol=0)
            if kind=='ePL_KRLS_DISCO':
                np.testing.assert_allclose(np.asarray(row[1]).T,b.kernel.dictionary,atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.asarray(row[5]).reshape(-1,1),b.kernel.coefficients,atol=1e-12,rtol=0)
            else:
                cidx=6 if kind=='eMG' else (3 if kind in ('eTS','exTS','Simpl_eTS') else 2)
                np.testing.assert_allclose(np.asarray(row[cidx]).ravel(),b.affine.ravel(),atol=1e-12,rtol=0)
            if kind=='eMG':np.testing.assert_allclose(row[4],b.covariance,atol=1e-12,rtol=0)
            groups[str(b.id)]=gs
        # Shared settings are not allocated as replicated local slots. These
        # groups are a report of selected global geometry settings, not all state.
        for k in ('sigma','alpha','r','w'):
            x=getattr(model,k,None)
            if isinstance(x,Real) and not isinstance(x,bool):shared.append(CountGroup('global '+k,numeric_slots(x),f'model.{k}; shared configuration'))
    audit={'rule_counts':{k:sum(g.count for g in v) for k,v in groups.items()},'groups':{k:[asdict(g) for g in v] for k,v in groups.items()},'shared_groups':[asdict(g) for g in shared],'counting_convention':COUNT_CONVENTION,'limitations':notes}
    if kind in ('Simpl_eTS','ePL_KRLS_DISCO'):
        return None,audit
    inv=gaussian_inventory(snapshot,groups,counting_convention=COUNT_CONVENTION,shared_groups=shared,exclusions=tuple(notes)+('Identifiers, logs, RNG, model-global settings, derived last-input firing caches excluded from local counts. Reported shared groups are not exhaustive.',),source=f'Alves {UPSTREAM_VERSION} inspected {kind} native layout')
    return inv,audit

@dataclass(frozen=True)
class KaikeCapture:
    audit_input: object
    compatibility: object
    inventory: dict
    validation: dict
    source: dict


def capture_kaike(model, X_reference, *, reference_id, model_id=None, coordinate_system='fixed normalized unit cube', adapter=None, atol=1e-9, rtol=1e-8):
    """Inspect an already fitted exact upstream type. Prediction is evaluated
    on a deepcopy because upstream predict can update cached/adaptation fields.
    No training/repair or hidden normalization; raw/normalized values checked.
    """
    import numpy as np
    from iefs import ModelAdapter
    from .compatibility import Capability
    kind,source=require_reviewed_model(model)
    ad=ModelAdapter(model) if adapter is None else adapter
    if ad.model is not model:raise ValueError('Adapter belongs to a different model')
    before=pickle.dumps(model,protocol=5)
    base=ad.snapshot();X=base.validate_X(X_reference)
    a=from_iefs_base(base,domain=((0.,1.),)*base.d,model_id=model_id or 'Alves '+kind,coordinate_system=coordinate_system,reference_id=reference_id,version=UPSTREAM_VERSION,evolving=True,persistent_ids=False)
    if np.any((X<0)|(X>1)):raise ValueError('Use declared fixed normalized coordinates')
    inv,inv_report=_inventory(model,base,a.snapshot,kind)
    clone=copy.deepcopy(model);actual=[];native_raw=[];native_norm=[];score_checks=0
    for x in X:
        if kind=='ENFS_Uni0':
            from evolvingfuzzysystems.classification import FuzzyUtils
            raw=[float(FuzzyUtils.orneuron(FuzzyUtils.gaussian_membership(x,r.center,r.sigma),r.w)) for r in clone.rules]
            norm=np.asarray(clone._compute_rule_outputs(x),float);p=clone.predict_one(x)
            np.testing.assert_allclose(base.explain(x)['scores'],clone._forward_scores(x),atol=atol,rtol=rtol);score_checks+=1
        else:
            p=clone.predict(x.reshape(1,-1))[0]
            # Native predict writes the raw compatibility/tau and normalized lambda.
            ir,iw={'ePL':(8,7),'ePL_plus':(15,7),'eMG':(2,8),'eTS':(7,8),'exTS':(8,9),'Simpl_eTS':(7,8),'ePL_KRLS_DISCO':(11,None)}[kind]
            raw=[float(np.asarray(r[ir]).item()) for r in clone.parameters_list]
            norm=None if iw is None else [float(np.asarray(r[iw]).item()) for r in clone.parameters_list]
        native_raw.append(raw);actual.append(np.asarray(p).item())
        if norm is not None:native_norm.append(norm)
    raw=np.asarray(native_raw,float);extracted=tuple(base.explain(x)['prediction'] for x in X);extracted=tuple(np.asarray(v).item() for v in extracted)
    extracted_raw = base.raw(X)
    np.testing.assert_allclose(raw,extracted_raw,atol=atol,rtol=rtol)
    norm=np.asarray(native_norm,float) if native_norm else None
    if norm is not None:np.testing.assert_allclose(norm,base.aggregation_weights(X),atol=atol,rtol=rtol)
    if base.task=='classification':
        if tuple(actual)!=extracted:raise AssertionError('Prediction fidelity mismatch')
    else:np.testing.assert_allclose(actual,extracted,atol=atol,rtol=rtol)
    if before!=pickle.dumps(model,protocol=5):raise AssertionError('Original model changed during capture')
    # Normalized evidence excludes zero-sum rows; do not silently renormalize.
    weights=tuple(map(tuple,norm)) if norm is not None and np.allclose(norm.sum(axis=1),1.,atol=1e-8,rtol=0) else None
    # DISCO's routing compatibility is not a fuzzy rule firing. Keep its
    # empirical verification separate; do not score coverage on auxiliary geometry.
    winner_routing = kind == 'ePL_KRLS_DISCO'
    if winner_routing:
        a=replace(a,snapshot=replace(a.snapshot,rules=tuple(replace(r,terms=None) for r in a.snapshot.rules),weight_semantics='unknown'))
    activation=None if winner_routing else ActivationEvidence(a.snapshot.ids,tuple(map(tuple,raw)),reference_id,'native',weights)
    a=replace(a,activations=activation,fidelity=FidelityEvidence(tuple(actual),extracted,reference_id,base.task,atol,rtol),granules=None if inv is None else inv.evidence(a.snapshot))
    v={
        'prediction_checks': len(X),
        'raw_activation_checks': int(raw.size),  # legacy combined total
        'fuzzy_firing_checks': 0 if winner_routing else int(raw.size),
        'routing_compatibility_checks': int(raw.size) if winner_routing else 0,
        'normalized_weight_checks': 0 if norm is None else int(norm.size),
        'score_vector_checks': score_checks,
        'max_raw_abs_error': float(np.max(np.abs(raw-extracted_raw))),
        'max_prediction_abs_error': None if base.task=='classification' else float(np.max(np.abs(np.asarray(actual)-np.asarray(extracted)))),
        'original_unchanged': True,
        'identity_scope': 'Snapshot-local rule IDs',
        'raw_semantics': 'Native distance/correlation compatibility' if winner_routing else 'Native fuzzy firing or weighted output',
    }
    compat=assess_compatibility(a,limitations=LIMITATIONS[kind])
    verified = {
        'raw_activations': Capability('raw_activations','VERIFIED_ON_PROBES',f'{raw.size} native firing comparisons',''),
    }
    if weights is not None:
        verified['normalized_weights'] = Capability('normalized_weights','VERIFIED_ON_PROBES',f'{norm.size} native aggregation weight comparisons','')
    if winner_routing:
        for key in ('raw_activations', 'normalized_weights'):
            verified[key] = Capability(key, 'NOT_APPLICABLE', 'Winner routing by distance and correlation', '')
        verified['consequent_representation'] = Capability(
            'consequent_representation', 'UNSUPPORTED_REPRESENTATION',
            'The prediction bridge evaluated the local KRLS function',
            'Extend the audit schema to expose the dictionary, kernel, coefficients and routing.',
        )
    capabilities = tuple(verified.get(c.name, c) for c in compat.capabilities)
    capabilities += (Capability(
        'local_parameter_inventory', 'AVAILABLE',
        f"Named stored numeric groups for {len(inv_report['rule_counts'])} rules",
        '',
    ),)
    if inv is not None:
        geometry = Capability('leite_geometry', 'AVAILABLE', inv.volume_convention, '')
    elif winner_routing:
        geometry = Capability(
            'leite_geometry', 'UNSUPPORTED_REPRESENTATION',
            'Distance/correlation winner regions with KRLS consequents',
            'Define the actual routed regions on a common domain and validate their volume calculation.',
        )
        capabilities += (Capability(
            'native_routing_compatibility', 'VERIFIED_ON_PROBES',
            f'{raw.size} native distance/correlation compatibility comparisons',
            '',
        ),)
    else:
        geometry = Capability(
            'leite_geometry', 'UNSUPPORTED_REPRESENTATION', 'Product Cauchy antecedents',
            'Specify a finite Cauchy activation contour and validate a shared volume convention.',
        )
    compat = replace(compat, capabilities=capabilities + (geometry,))
    return KaikeCapture(a,compat,inv_report,v,source)
