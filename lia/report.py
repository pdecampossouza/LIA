"""Portable audit artifacts. No composite universal interpretability score."""
from dataclasses import dataclass,asdict
from collections import Counter
from pathlib import Path
import csv,json,html
from .engine import Status,CriterionResult


def _json(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)
def _stats(results):
    n=Counter(r.status.value for r in results)
    counts={s.value:n[s.value] for s in Status}
    applicable=len(results)-n['NOT_APPLICABLE'];decided=n['PASS']+n['FAIL'];evaluated=decided+n['MEASURED']
    return {'counts':counts,'applicable':applicable,'decided':decided,'evaluated':evaluated,
            'pass_fraction_among_decided':n['PASS']/decided if decided else None,
            'evidence_fraction_among_applicable':evaluated/applicable if applicable else None,
            'decision_fraction_among_applicable':decided/applicable if applicable else None}

def _latex(x):
    # Character-wise escaping, avoiding recursive substitutions.
    return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}'}.get(c,c) for c in str(x))
def _val(v):return '—' if v is None else f'{v:.6g}'
def _accept(r):
    if r.acceptance is None:return 'No decision threshold'
    a=r.acceptance
    return f"{a.get('condition',a.get('operator',''))} {a.get('value','')} ({a.get('origin','')})"

@dataclass(frozen=True)
class AuditReport:
    model_id: str
    model_version: str
    coordinate_system: str
    domain: tuple
    profiles: tuple[str,...]
    results: tuple[CriterionResult,...]
    audit_version: str='0.1.0a3'
    task: str|None=None
    def by_id(self,id):
        for r in self.results:
            if r.id==id:return r
        raise KeyError(id)
    @property
    def statistics(self):return _stats(self.results)
    @property
    def profile_statistics(self):return {p:_stats([r for r in self.results if p in r.profiles]) for p in self.profiles}
    @property
    def passed(self):
        """Strict complete selected-profile result; not a certification.
        If any observed criterion fails, False. True only when all applicable
        criteria have decisions and all pass. Measured/unknown/error -> None.
        Most research profiles deliberately include descriptive measures.
        """
        s=self.statistics
        if s['counts']['FAIL']:return False
        if s['applicable'] and s['counts']['PASS']==s['applicable']:return True
        return None
    def summary(self,*,print_output=True):
        lines=[f'LIA {self.audit_version} | {self.model_id} ({self.model_version})',f'Profiles: {", ".join(self.profiles)}',f'Coordinate system: {self.coordinate_system}']
        lines += [f'{r.id:29s} {r.status.value:15s} {_val(r.value):>12s}  {r.message}' for r in self.results]
        st=self.statistics;lines.append(' | '.join(f'{k}: {v}' for k,v in st['counts'].items()))
        for k in ('pass_fraction_among_decided','evidence_fraction_among_applicable','decision_fraction_among_applicable'):
            v=st[k];lines.append(f'{k}: '+('undefined' if v is None else f'{100*v:.1f}%'))
        lines.append('Scope-specific evidence only; no universal certification.')
        text='\n'.join(lines)
        if print_output:print(text)
        return text
    def recommendations(self):
        return [{'id':r.id,'status':r.status.value,'message':r.message,'recommendation':r.recommendation} for r in self.results if r.status in (Status.FAIL,Status.UNKNOWN,Status.ERROR)]
    def to_dict(self):return {**asdict(self),'statistics':self.statistics,'profile_statistics':self.profile_statistics,'passed':self.passed}
    def export_json(self,path):
        p=Path(path);p.write_text(_json(self.to_dict())+'\n',encoding='utf-8');return p
    def export_csv(self,path):
        p=Path(path)
        with p.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['model','version','criterion','profiles','status','value','scope','source','location','implementation','requirements','acceptance','message','details','mechanism_evidence','recommendation'])
            for r in self.results:w.writerow([self.model_id,self.model_version,r.id,';'.join(r.profiles),r.status.value,r.value,r.scope,r.source,r.location,r.implementation,r.requirements,_json(r.acceptance),r.message,_json(r.details),_json(r.mechanism_evidence),r.recommendation])
        return p
    def export_latex(self,path):
        p=Path(path)
        lines=[r'% Requires booktabs and longtable; UTF-8 LaTeX.',r'\begin{longtable}{p{.46\linewidth}ll}',r'\toprule Criterion & Status & Value \\ \midrule',r'\endhead']
        lines += [' & '.join(_latex(v) for v in (r.title,r.status.value,_val(r.value)))+r' \\' for r in self.results]
        lines += [r'\bottomrule',r'\end{longtable}']
        p.write_text('\n'.join(lines)+'\n',encoding='utf-8');return p
    def export_html(self,path):
        p=Path(path);e=lambda v:html.escape(str(v),quote=True)
        st=self.statistics;cards=''.join(f'<div class="metric"><strong>{v}</strong><span>{e(k)}</span></div>' for k,v in st['counts'].items())
        def pct(k):return 'undefined' if st[k] is None else f'{100*st[k]:.1f}%'
        profiles=''.join(f'<tr><th>{e(k)}</th><td>{v["evaluated"]}/{v["applicable"]}</td><td>{v["counts"]["PASS"]}/{v["decided"]}</td><td>{v["counts"]["UNKNOWN"]+v["counts"]["ERROR"]}</td></tr>' for k,v in self.profile_statistics.items())
        body=[]
        for r in self.results:
            evidence=_json({'details':r.details,'architectural_evidence':r.mechanism_evidence})
            body.append(f'<section class="criterion"><div class="top"><h3>{e(r.title)}</h3><span class="state {r.status.value.lower()}">{e(r.status.value)}</span></div><p class="muted">{e(r.id)} · {e(", ".join(r.profiles))} · {e(r.scope)}</p><p><strong class="value">{e(_val(r.value))}</strong> <span>{e(_accept(r))}</span></p><p>{e(r.message)}</p><p><b>Source:</b> {e(r.source)} · {e(r.location)}<br><b>Implementation:</b> {e(r.implementation)}<br><b>Required evidence:</b> {e(r.requirements)}</p><p><b>Research recommendation:</b> {e(r.recommendation)}</p><details><summary>Evidence record</summary><pre>{e(evidence)}</pre></details></section>')
        page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LIA · {e(self.model_id)}</title><style>
:root{{--ink:#263044;--muted:#607082;--line:#dce1ea;--accent:#5d4b8a;--paper:#f5f6fa}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,sans-serif}}main{{max-width:1060px;margin:auto;padding:32px 22px 60px}}header{{padding:30px 34px;background:#302a49;color:white;border-radius:12px}}header h1{{margin:.25em 0;font-size:clamp(24px,4vw,36px)}}header p{{margin:.4em 0;color:#e4def3}}.eyebrow{{letter-spacing:.16em;font-size:12px;text-transform:uppercase}}h2{{margin:30px 0 12px;font-size:21px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;margin:18px 0}}.metric,.criterion,table,.note{{background:white;border:1px solid var(--line);border-radius:8px;padding:14px}}.metric strong{{display:block;font-size:25px}}.metric span{{font-size:11px;letter-spacing:.05em;color:var(--muted)}}.note{{margin:16px 0}}table{{border-collapse:separate;width:100%;border-spacing:0;padding:0}}td,th{{padding:12px;border-bottom:1px solid var(--line);text-align:left}}tr:last-child td,tr:last-child th{{border-bottom:0}}.criterion{{margin:12px 0;padding:18px 20px;break-inside:avoid}}.top{{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}}h3{{margin:0;font-size:17px}}.state{{font-size:11px;font-weight:700;letter-spacing:.03em;white-space:nowrap;color:#566273;background:#eceef3;padding:4px 8px;border-radius:4px}}.pass{{background:#e5f1eb;color:#246548}}.fail,.error{{background:#faeae7;color:#9e3f36}}.value{{font-size:21px;margin-right:8px;color:var(--accent)}}.muted{{color:var(--muted);font-size:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f3f7;padding:12px;font:12px/1.5 monospace}}summary{{cursor:pointer;color:var(--accent);font-weight:600}}footer{{color:var(--muted);margin-top:24px;font-size:12px}}@media print{{body{{background:white}}main{{padding:0}}header{{background:white;color:var(--ink);border:1px solid var(--line)}}header p{{color:var(--muted)}}}}
</style></head><body><main><header><div class="eyebrow">LIA · Research preview {e(self.audit_version)}</div><h1>Interpretability passport</h1><p>{e(self.model_id)} · {e(self.model_version)}</p><p>From interpretability claims to reproducible evidence.</p></header><div class="grid">{cards}</div><div class="note"><b>Pass among decided:</b> {pct('pass_fraction_among_decided')} · <b>Evidence among applicable:</b> {pct('evidence_fraction_among_applicable')} · <b>Decision coverage:</b> {pct('decision_fraction_among_applicable')}<br>Thresholds are protocol-specific. Measured, unknown and not applicable are distinct. No universal certification or human comprehension guarantee.<br><b>Coordinates:</b> {e(self.coordinate_system)} · <b>Domain:</b> {e(self.domain)}</div><h2>Scientific profiles</h2><table><thead><tr><th>Profile</th><th>Evidence/applicable</th><th>Passed/decided</th><th>Unknown/error</th></tr></thead><tbody>{profiles}</tbody></table><h2>Criterion evidence</h2>{''.join(body)}<footer>Independent research preview. Sources and implementation conventions are included with each criterion. No endorsement by cited authors implied.</footer></main></body></html>'''
        p.write_text(page,encoding='utf-8');return p

@dataclass(frozen=True)
class ComparisonMatrix:
    reports: tuple[AuditReport,...]
    def __post_init__(self):
        if not self.reports or len({r.model_id for r in self.reports})!=len(self.reports):raise ValueError('Unique named audit reports required')
    def rows(self):
        ids=list(dict.fromkeys(r.id for p in self.reports for r in p.results))
        return [{'criterion':i,'models':{p.model_id:next(({'status':r.status.value,'value':r.value,'acceptance':r.acceptance,'scope':r.scope} for r in p.results if r.id==i),{'status':'NOT_EVALUATED','value':None}) for p in self.reports}} for i in ids]
    def export_csv(self,path):
        p=Path(path)
        with p.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['criterion']+[f'{p.model_id} status' for p in self.reports]+[f'{p.model_id} value' for p in self.reports]+[f'{p.model_id} acceptance' for p in self.reports])
            for row in self.rows():
                v=[row['models'][p.model_id] for p in self.reports];w.writerow([row['criterion']]+[r['status'] for r in v]+[r['value'] for r in v]+[_json(r.get('acceptance')) for r in v])
        return p
    def export_latex(self,path):
        p=Path(path);cols='l'+'l'*len(self.reports)
        lines=[r'% Requires booktabs; compare protocols before comparing statuses.',r'\begin{tabular}{'+cols+'}',r'\toprule',' & '.join(['Criterion']+[_latex(r.model_id) for r in self.reports])+r' \\ \midrule']
        for row in self.rows():lines.append(' & '.join([_latex(row['criterion'])]+[_latex(row['models'][r.model_id]['status']) for r in self.reports])+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}'];p.write_text('\n'.join(lines)+'\n',encoding='utf-8');return p
    def export_html(self,path):
        p=Path(path);e=lambda v:html.escape(str(v),quote=True)
        head=''.join(f'<th>{e(r.model_id)}<small>{e(r.model_version)}</small></th>' for r in self.reports)
        body=[]
        for row in self.rows():
            cells=[]
            for r in self.reports:
                x=row['models'][r.model_id];st=x['status'];v=_val(x['value']);accept=x.get('acceptance');scope=x.get('scope','not evaluated')
                detail='No decision threshold' if not accept else f"{accept.get('condition',accept.get('operator',''))} {accept.get('value','')} — {accept.get('origin','')}"
                cells.append(f'<td><span class="{e(st.lower())}">{e(st)}</span><b>{e(v)}</b><small>{e(scope)}</small><details><summary>Policy</summary>{e(detail)}</details></td>')
            body.append(f'<tr><th scope="row">{e(row["criterion"])}</th>{"".join(cells)}</tr>')
        page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LIA · Comparative matrix</title><style>
*{{box-sizing:border-box}}body{{background:#f5f6fa;color:#263044;font:14px/1.5 system-ui,sans-serif;margin:0}}main{{max-width:1450px;margin:auto;padding:28px 20px}}header{{padding:26px 30px;background:#302a49;color:white;border-radius:10px}}header h1{{margin:.2em 0;font-size:30px}}header p{{color:#e4def3}}.scroll{{overflow-x:auto;background:white;border:1px solid #dce1ea;border-radius:8px}}table{{border-collapse:separate;border-spacing:0;width:100%;min-width:800px}}th,td{{padding:12px;border-bottom:1px solid #e1e4eb;border-right:1px solid #e1e4eb;text-align:left;vertical-align:top;min-width:142px}}thead th{{background:#e8e4f2;position:sticky;top:0}}th:first-child{{position:sticky;left:0;background:#f3f1f8;min-width:225px;z-index:1}}thead th:first-child{{z-index:2}}span{{display:inline-block;background:#eceef3;padding:3px 6px;border-radius:4px;font-size:10px;font-weight:700;letter-spacing:.03em}}.pass{{background:#e5f1eb;color:#246548}}.fail,.error{{background:#faeae7;color:#9e3f36}}td b,small{{display:block;margin-top:4px}}small,details{{color:#607082;font-size:11px;overflow-wrap:anywhere}}summary{{cursor:pointer}}.note{{margin:20px 0;color:#526174}}
</style></head><body><main><header><small style="color:#e4def3">LIA · Research preview</small><h1>Comparative evidence matrix</h1><p>{len(self.reports)} model reports · {len(body)} distinct criteria</p></header><p class="note">Descriptive comparison only. Compare the scope, acceptance limits, reference data and implementation conventions before interpreting differences. NOT_EVALUATED is different from UNKNOWN and NOT_APPLICABLE. No pooled rank.</p><div class="scroll"><table><thead><tr><th>Criterion</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div></main></body></html>'''
        p.write_text(page,encoding='utf-8');return p
    def export_json(self,path):
        p=Path(path);p.write_text(_json({'note':'Descriptive matrix; thresholds, scopes and evidence may differ. No pooled rank.','reports':[r.to_dict() for r in self.reports],'matrix':self.rows()})+'\n',encoding='utf-8');return p
