"""Independent reference evolving TS learners for exercising LIA, not published baselines.
Requires numpy, scikit-learn and IEFS. Deterministic paired prequential protocol.
The reference learners are not proposed as new state-of-the-art algorithms.
"""
from dataclasses import replace
from pathlib import Path
import hashlib, json, os, math, csv
import numpy as np
from iefs import FuzzyRule, RuleBase, product_and
from sklearn.datasets import load_diabetes
from lia import (from_iefs_base, gaussian_inventory, CountGroup, TimedSnapshot,
                 audit, Policy, ComparisonMatrix, Status)

OUT=Path(os.environ.get('LIA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'results'))/'ts_audit'

class ReferenceTS:
    """Novelty births + winner Welford moments + local weighted RLS.
    No rule pruning, no adaptation using future labels, fixed geometry floor.
    Diagonal/full variants differ in covariance state only.
    """
    def __init__(self,mode,d=2,max_rules=8):
        self.mode=mode;self.d=d;self.max_rules=max_rules;self.rules=[];self.next_id=0
    def _new(self,x,y):
        self.next_id+=1
        self.rules.append(dict(id=f'R{self.next_id:03}',center=x.copy(),n=1,m2=np.zeros(self.d) if self.mode=='diagonal' else np.zeros((self.d,self.d)),coef=np.r_[y,np.zeros(self.d)],P=np.eye(self.d+1)*20))
    def cov(self,r):
        a=r['m2']/max(r['n']-1,1)
        # Fixed floor/prior, common to both variants; convex shrinkage for stability.
        if r['n']<3:return np.eye(self.d)*.09**2
        a=np.diag(a) if self.mode=='diagonal' else a
        return .95*a+.05*np.diag(np.diag(a))+np.eye(self.d)*.06**2
    def raw(self,x):
        return np.array([math.exp(-.5*((x-r['center'])@np.linalg.solve(self.cov(r),x-r['center']))) for r in self.rules])
    def predict_one(self,x):
        a=self.raw(x);w=a/a.sum() if a.sum()>1e-15 else np.ones(len(a))/len(a)
        return float(w@np.array([np.r_[1.,x]@r['coef'] for r in self.rules]))
    def learn_one(self,x,y):
        if not self.rules:self._new(x,y);return
        a=self.raw(x)
        if a.max()<.135 and len(a)<self.max_rules:self._new(x,y)
        else:
            r=self.rules[int(a.argmax())];n=r['n']+1;delta=x-r['center'];c=r['center']+delta/n
            r['m2']+=(delta*(x-c) if self.mode=='diagonal' else np.outer(delta,x-c));r['center']=c;r['n']=n
        a=self.raw(x);w=a/a.sum() if a.sum()>1e-15 else np.ones(len(a))/len(a);phi=np.r_[1.,x]
        for r,wi in zip(self.rules,w):
            v=r['P']@phi;den=.995+wi*(phi@v);k=wi*v/den
            r['coef']+=k*(y-phi@r['coef']);P=(r['P']-np.outer(k,v))/.995;r['P']=(P+P.T)/2
    def base(self):
        rules=[]
        for r in self.rules:
            cov=self.cov(r);s=np.sqrt(np.diag(cov));c=r['center'];coef=r['coef']
            rules.append(FuzzyRule(r['id'],c,s,np.ones(self.d),'AND',np.array([coef[0]]),lambda a,w: float(np.prod(a)),float(r['n']),'diagonal product Gaussian' if self.mode=='diagonal' else 'full covariance joint Gaussian',affine=coef[:,None],covariance=cov if self.mode!='diagonal' else None))
        return RuleBase(tuple(rules),('target',),np.zeros(1),normalize=True,name='ReferenceTS-'+self.mode,task='regression')
    def groups(self):
        return {r['id']:[CountGroup('center',int(r['center'].size),'reference learner center'),CountGroup('second moment',int(r['m2'].size),'reference learner stored M2; covariance derived'),CountGroup('support',1,'reference learner n'),CountGroup('local affine coefficients',int(r['coef'].size),'reference learner intercept and slopes'),CountGroup('local RLS matrix',int(r['P'].size),'reference learner P; local, not coupled')] for r in self.rules}


def data(kind,seed):
    rng=np.random.default_rng(seed)
    if kind=='synthetic_drift':
        n=260;z=rng.uniform(.05,.95,n);x=np.column_stack([z,np.clip(.75*z+.25*rng.uniform(0,1,n),0,1)])
        y=np.where(np.arange(n)<170,.1+.7*x[:,0]-.2*x[:,1],.75-.6*x[:,0]+.15*x[:,1])+rng.normal(0,.015,n)
        Xref=rng.uniform(0,1,(60,2));warm=80;scale=1.;meta={'drift_step':170,'description':'correlated inputs; abrupt target-function change; independent fixed reference probes'}
    else:
        d=load_diabetes();p=rng.permutation(len(d.data));raw=d.data[p][:,[2,3]];target=d.target[p];warm=100
        lo=raw[:warm].min(0);hi=raw[:warm].max(0);u=(raw-lo)/(hi-lo);clip_count=int(np.sum((u<0)|(u>1)))
        x=np.clip(u[:-60],0,1);Xref=np.clip(u[-60:],0,1);ylo=target[:warm].min();scale=float(np.ptp(target[:warm]));y=(target[:-60]-ylo)/scale
        meta={'description':'scikit-learn Diabetes regression; shuffled static data (not a temporal clinical stream); BMI and blood pressure only; 60 fixed reference probes excluded from training; warm-up-only input and target scaling; clip inputs to [0,1], not targets','input_coordinates_clipped':clip_count,'target_scale':scale}
    return x,y,Xref,warm,scale,meta


def run():
    OUT.mkdir(parents=True,exist_ok=True);records=[];reports=[];curves=[]
    for kind in ('synthetic_drift','diabetes_shuffled'):
        for seed in (7,19,42):
            X,y,Xref,warm,scale,meta=data(kind,seed);ref_id='fixed probe SHA256 '+hashlib.sha256(Xref.tobytes()).hexdigest()
            for mode in ('diagonal','full_covariance'):
                m=ReferenceTS(mode);name=f'{kind}-{mode}-s{seed}';history=[];err=[];captures=[];n_pred=0;n_raw=0;last=None
                capture_steps={warm,len(X),*range(warm+50,len(X),50)}
                for i,(x,t) in enumerate(zip(X,y),1):
                    if i>warm:
                        pred=m.predict_one(x);err.append((pred-float(t))**2)
                    m.learn_one(x,float(t))
                    if i<warm:continue
                    b=m.base();a=from_iefs_base(b,domain=((0.,1.),)*2,model_id=name,coordinate_system='fixed warm-up normalized x,y',version='reference TS 1',evolving=True,persistent_ids=True)
                    history.append(TimedSnapshot(i,a.snapshot))
                    if i not in capture_steps:continue
                    # Independent native solve vs IEFS representation: compare raw values and predictions.
                    raw=np.stack([m.raw(z) for z in Xref]);np.testing.assert_allclose(b.raw(Xref),raw,atol=1e-10,rtol=1e-9)
                    n_raw+=raw.size
                    a=from_iefs_base(b,domain=((0.,1.),)*2,model_id=name,coordinate_system='fixed warm-up normalized x,y',version='reference TS 1',evolving=True,persistent_ids=True,reference_id=ref_id,X_reference=Xref,native_predict=m.predict_one)
                    g=gaussian_inventory(a.snapshot,m.groups(),counting_convention='LIA local-state-v1: actual stored numerical slots, local P included, derived covariance excluded',exclusions=('Global fixed settings and derived covariance not counted.','No claim that 2-sigma volume captures all probabilistic mass.'),source='Independent TS reference implementation examples/ts_audit.py')
                    a=replace(a,granules=g.evidence(a.snapshot),history=tuple(history));r=audit(a,policy=Policy(epsilon=.135,target_range=1.,threshold_origin='Illustrative normalized regression protocol'))
                    assert r.statistics['counts']['ERROR']==0,r.summary(print_output=False)
                    assert r.by_id('rules.extraction_fidelity').status is Status.PASS,r.by_id('rules.extraction_fidelity')
                    assert r.by_id('leite.index').status is Status.MEASURED
                    if len(history)>1:assert r.by_id('temporal.affine_impact').status is Status.MEASURED
                    n_pred+=len(Xref);last=r
                    le=r.by_id('leite.index');row={'step':i,'rules':len(m.rules),'index':le.value,'equilibrium':le.details['equilibrium'],'mean_parameters':le.details['mean_parameters'],'center_cross':r.by_id('rules.center_cross').value,'consistency':r.by_id('rules.consistency').value,'projected_completeness':r.by_id('partition.completeness').value,'rmse_so_far':math.sqrt(sum(err)/len(err))*scale if err else None}
                    captures.append(row);curves.append({'dataset':kind,'seed':seed,'geometry':mode,**row})
                assert last is not None
                records.append({'dataset':kind,'seed':seed,'geometry':mode,'prequential_rmse':math.sqrt(sum(err)/len(err))*scale,'online_predictions':len(err),'probe_predictions':n_pred,'raw_activation_comparisons':n_raw,'captures':captures,'protocol':meta});reports.append(last)
                last.export_json(OUT/(name+'.json'));last.export_html(OUT/(name+'.html'))
                print(name,'RMSE',round(records[-1]['prequential_rmse'],5),'II',round(captures[-1]['index'],6),'fidelity',n_pred,flush=True)
    matrix=ComparisonMatrix(tuple(reports));matrix.export_html(OUT/'comparison.html');matrix.export_csv(OUT/'comparison.csv');matrix.export_latex(OUT/'comparison.tex');matrix.export_json(OUT/'comparison.json')
    with (OUT/'curves.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    out={'runs':records,'total_online_predictions':sum(x['online_predictions'] for x in records),'total_probe_predictions':sum(x['probe_predictions'] for x in records),'total_raw_activation_comparisons':sum(x['raw_activation_comparisons'] for x in records),'total_captures':sum(len(x['captures']) for x in records),'note':'Reference TS implementations for adapter validation, not published external methods or performance superiority. Seed variation, fixed paired streams; real dataset randomized, not a genuine time series.'}
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k!='runs'},indent=2))
if __name__=='__main__':run()
