"""Cohort-relative Leite index (author suggestion, December 2026).
The published 2024 equation is unchanged. No global or cross-cohort ranking.
"""
from dataclasses import dataclass,asdict
from math import isfinite
from pathlib import Path
import csv,json,html
from .schema import nonblank,number

@dataclass(frozen=True)
class RelativeJJRow:
    model: str
    raw: float|None
    relative: float|None
    status: str
    reason: str

@dataclass(frozen=True)
class RelativeJJ:
    cohort_id: str
    denominator: float|None
    rows: tuple[RelativeJJRow,...]
    complete: bool
    signature: dict|None
    note: str
    def to_dict(self): return asdict(self)
    def export_json(self,path):
        p=Path(path);p.write_text(json.dumps(self.to_dict(),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');return p
    def export_csv(self,path):
        p=Path(path)
        with p.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['cohort','model','JJ_raw','JJ_relative','denominator','complete','status','reason'])
            for r in self.rows:w.writerow([self.cohort_id,r.model,r.raw,r.relative,self.denominator,self.complete,r.status,r.reason])
        return p
    def export_latex(self,path):
        from .report import _latex
        p=Path(path);fmt=lambda v:'--' if v is None else f'{v:.6g}'
        lines=[r'% Requires booktabs. Cohort-relative JJ is not an absolute score.',r'\begin{tabular}{lrrl}',r'\toprule Model & $JJ$ & $JJ_{rel}$ & Status \\ \midrule']
        lines += [' & '.join((_latex(r.model),fmt(r.raw),fmt(r.relative),_latex(r.status)))+r' \\' for r in self.rows]
        lines += [r'\bottomrule',r'\end{tabular}'];p.write_text('\n'.join(lines)+'\n',encoding='utf-8');return p
    def export_html(self,path):
        p=Path(path);e=lambda v:html.escape(str(v),quote=True);fmt=lambda v:'—' if v is None else f'{v:.6f}'
        rows=''.join(f'<tr><th>{e(r.model)}</th><td>{fmt(r.raw)}</td><td>{fmt(r.relative)}</td><td>{e(r.status)}</td><td>{e(r.reason)}</td></tr>' for r in self.rows)
        p.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LIA · Relative JJ</title><style>body{{font:15px/1.6 system-ui;color:#263044;background:#f6f5fa;max-width:1080px;margin:32px auto;padding:0 20px}}h1{{color:#514173}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}thead{{background:#e8e4f2}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.scroll{{overflow-x:auto}}</style><h1>Cohort-relative JJ</h1><p>{e(self.cohort_id)}</p><p><strong>Denominator:</strong> {fmt(self.denominator)} · Complete cohort: {e(self.complete)}</p><p>{e(self.note)}</p><div class="scroll"><table><thead><tr><th>Model</th><th>JJ raw</th><th>JJ relative</th><th>Status</th><th>Evidence</th></tr></thead><tbody>{rows}</tbody></table></div><h2>Comparison convention</h2><pre>{e(json.dumps(self.signature,indent=2,ensure_ascii=False))}</pre></html>''',encoding='utf-8');return p


def relative_jj(values, *, cohort_id, allow_partial=False):
    """Normalize declared comparable raw scores by the cohort maximum.
    Caller must establish comparability. None is missing, never zero.
    Default refuses normalization with missing cohort members. All-zero maximum
    gives undefined relative scores. Ties remain ties; no absolute pass threshold.
    """
    nonblank(cohort_id,'cohort ID')
    if not values:raise ValueError('Empty cohort')
    validated={}
    for k,v in values.items():
        nonblank(k,'model ID');validated[k]=None if v is None else number(v,'JJ')
        if v is not None and not 0<=validated[k]<=1:raise ValueError('JJ outside [0,1]')
    known=[v for v in validated.values() if v is not None];complete=len(known)==len(validated)
    mx=max(known,default=0.) if complete or allow_partial else None
    den=mx if mx is not None and mx>0 else None
    rows=[]
    for k,v in validated.items():
        if v is None:st,reason='UNKNOWN','Raw index unavailable; no substitution'
        elif den is None:st,reason='UNDEFINED','Incomplete cohort or nonpositive maximum'
        else:st,reason='MEASURED','Relative to declared cohort maximum' if complete else 'Partial cohort; denominator excludes unknown members'
        rows.append(RelativeJJRow(k,v,None if v is None or den is None else v/den,st,reason))
    note='JJ_rel = JJ / max(JJ). Depends on cohort membership; 1 means best raw index in this cohort, not perfect interpretability. Raw equation unchanged.'
    if not complete:note+=' Cohort incomplete; '+('explicit partial normalization.' if allow_partial else 'relative values withheld.')
    if len(known)==1:note+=' Only one measured model; relative ranking is uninformative.'
    if mx==0:note+=' Zero maximum; relative division undefined.'
    return RelativeJJ(cohort_id,den,tuple(rows),complete,None,note)


def compare_jj(reports, *, cohort_id, allow_partial=False):
    """Accept AuditReport objects or exported dicts. Require matching domain,
    coordinate system, and exact count/geometry conventions. The caller must
    declare a matched dataset, task, time, and evaluation protocol via cohort_id.
    """
    reports=[r.to_dict() if hasattr(r,'to_dict') else r for r in reports]
    values={};signature=None
    for r in reports:
        name=r['model_id']
        if name in values:raise ValueError('Duplicate model IDs in cohort')
        m=next((x for x in r['results'] if x['id']=='leite.index'),None)
        val=m.get('value') if m and m['status'] in ('MEASURED','PASS','FAIL') else None
        if val is not None:
            d=m['details']; sig={'domain':[list(x) for x in r['domain']], 'coordinate_system':r['coordinate_system'],'counting_convention':d['counting_convention'],'volume_convention':d['volume_convention'],'ambient_dimension':d['ambient_dimension'],'task':r.get('task')}
            if signature is None:signature=sig
            elif signature!=sig:raise ValueError('Incompatible geometry, coordinates or counting convention; split the cohort')
        values[name]=val
    from dataclasses import replace
    return replace(relative_jj(values,cohort_id=cohort_id,allow_partial=allow_partial),signature=signature)
