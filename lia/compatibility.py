"""Capability audit: distinct from a numerical interpretability judgment."""
from dataclasses import dataclass,asdict
from pathlib import Path
import json,html,csv
from .schema import AuditInput
from .engine import Status

@dataclass(frozen=True)
class Capability:
    name: str
    state: str
    evidence: str
    action: str

@dataclass(frozen=True)
class CompatibilityReport:
    model_id: str
    capabilities: tuple[Capability,...]
    limitations: tuple[str,...]=()
    def to_dict(self):return asdict(self)
    def export_json(self,path):
        p=Path(path);p.write_text(json.dumps(self.to_dict(),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');return p
    def export_csv(self,path):
        p=Path(path)
        with p.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['model','capability','state','evidence','action']);w.writerows((self.model_id,x.name,x.state,x.evidence,x.action) for x in self.capabilities)
        return p
    def export_html(self,path):
        p=Path(path);e=lambda s:html.escape(str(s),quote=True)
        rows=''.join(f'<tr><th>{e(x.name)}</th><td>{e(x.state)}</td><td>{e(x.evidence)}</td><td>{e(x.action)}</td></tr>' for x in self.capabilities)
        notes=''.join(f'<li>{e(x)}</li>' for x in self.limitations)
        p.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LIA · Adapter capability report</title><style>body{{font:15px/1.55 system-ui;max-width:1100px;margin:35px auto;padding:0 20px;color:#263044;background:#f6f5fa}}h1{{color:#514173}}table{{background:white;border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #ddd;vertical-align:top}}thead{{background:#e8e4f2}}.scroll{{overflow-x:auto}}</style><h1>Adapter capability report</h1><p>{e(self.model_id)}</p><p>Evidence availability is not proof of interpretability or a judgment on source-code quality.</p><div class="scroll"><table><thead><tr><th>Capability</th><th>State</th><th>Evidence</th><th>Next action</th></tr></thead><tbody>{rows}</tbody></table></div><h2>Limitations</h2><ul>{notes}</ul></html>''',encoding='utf-8');return p


def assess_compatibility(a:AuditInput, report=None, *, limitations=()):
    """Do not infer missing mechanisms from architecture names. A supported
    field is evidence availability only; pass/fail lives in the audit report."""
    s=a.snapshot;rs=s.rules;ts=[t for r in rs for t in (r.terms or ())];out=[]
    def add(n,ok,yes,no,action):out.append(Capability(n,'AVAILABLE' if ok else 'MISSING_EVIDENCE',yes if ok else no,'' if ok else action))
    add('rule_structure',True,f'{len(rs)} snapshot-local rule IDs','', '')
    add('antecedent_parameters',all(r.terms is not None for r in rs),', '.join(sorted({t.family for t in ts})),'Some rules lack encoded antecedents','Expose each actual membership family, parameters and feature index.')
    add('shared_membership_identity',bool(ts) and all(t.set_id is not None for t in ts),'Actual set IDs declared','No shared linguistic set IDs; numeric equality is not identity','Provide IDs, sharing relations and label semantics.')
    if s.geometry_role!='antecedent':out.append(Capability('native_antecedent_geometry','UNSUPPORTED_REPRESENTATION',s.geometry_role,'Expose native routing region geometry or a separately labeled surrogate.'))
    else:add('native_antecedent_geometry',True,'Antecedent geometry declared; not necessarily joint activation region','','')
    add('consequent_representation',all(r.consequent.kind not in ('unknown','kernel') for r in rs),', '.join(sorted({r.consequent.kind for r in rs})),'Incomplete or kernel consequent representation','Expose full local consequent function, parameters and output semantics.')
    if s.task=='classification':add('class_confidence',all(r.consequent.kind in ('confidence','class_label') for r in rs),'Explicit class labels or confidence semantics','Raw network scores do not establish class confidence','Provide real confidence or explicit class-label semantics; do not relabel raw scores.')
    else:out.append(Capability('class_confidence','NOT_APPLICABLE','Regression',''))
    add('feature_weight_semantics',bool(ts) and all(t.weight is not None for t in ts) and s.weight_semantics!='unknown',s.weight_semantics,'Weight semantics not available','Expose actual weights, operator and learned vs fixed provenance.')
    add('raw_activations',a.activations is not None,a.activations.origin if a.activations else '', 'No verified rule-ID-aligned raw activation matrix','Supply raw native activations and reference set; do not infer from normalized scores.')
    add('normalized_weights',a.activations is not None and a.activations.normalized_weights is not None,'Native or representation weights with declared origin','No normalized aggregation evidence','Expose native normalized firing weights if inference uses them; winner routing is not normalized TS.')
    if a.fidelity is None:out.append(Capability('prediction_fidelity','MISSING_EVIDENCE','No matched native/extracted predictions','Provide matched predictions on fixed probes.'))
    else:
        from math import isclose
        f=a.fidelity;ok=all(x==y if f.task=='classification' else isclose(x,y,abs_tol=f.atol,rel_tol=f.rtol) for x,y in zip(f.native,f.extracted))
        out.append(Capability('prediction_fidelity','VERIFIED_ON_PROBES' if ok else 'MISMATCH',f'{len(f.native)} paired predictions on {f.reference_id}','' if ok else 'Repair adapter; do not use its quantitative claims.'))
    add('leite_inventory',a.granules is not None,a.granules.inventory_source if a.granules else '', 'Comparable volumes or local parameter inventory unavailable','Expose local/shared numeric groups and a justified common volume convention.')
    add('persistent_ids',s.identity_semantics=='persistent','Persistent IDs declared','Snapshot/object identity is not stable lineage','Expose persistent rule IDs, births, removals and merge/split lineage.')
    add('temporal_history',len(a.history)>=2 and s.identity_semantics=='persistent',f'{len(a.history)} captures','No persistent chronological history','Record immutable snapshots, step IDs and event lineage.')
    add('paired_performance',a.performance is not None,'Paired classification accuracy supplied','No matched accuracy comparator','For thesis Eq.5.1 use same samples, metric, step and tolerance; regression needs separate adaptation.')
    add('architectural_evidence',bool(a.mechanisms),f'{len(a.mechanisms)} declared/inspected/tested records','No mechanism evidence supplied','Document and test explicit mechanisms rather than infer them from scores.')
    add('external_knowledge_validation',any(v.source_kind!='simulated' for v in a.validations),'Independent validation records supplied','No independent external validation','Collect expert/document/prior-knowledge evidence; simulation is not human validation.')
    return CompatibilityReport(s.model_id,tuple(out),tuple(limitations))
