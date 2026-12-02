"""Optional trained-model bridge smoke/diagnostic run (not a leaderboard).
Run with installed IEFS and HEFS. Models are original research reconstructions.
Uses a synthetic normalized stream, paired held-out probes, no real users.
"""
from dataclasses import replace
from pathlib import Path
import os
import hashlib, json
import numpy as np
import iefs, hefs
from iefs import ModelAdapter
from iefs.models import IEFNN,ENFSUni0,EFNNNullUni,ESODAFNN,EFNNAct
from hefs import EFNNGen,EFNCU,EFNCExp
from hefs.iefs_adapter import register_iefs_adapters
from lia import *

OUT=Path(os.environ.get('LIA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'results'))/'bridge_audit'
POLICY=Policy(epsilon=.135,simplicity_tolerance=.02,threshold_origin='Illustrative normalized-stream protocol; thesis example epsilon')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);X=rng.uniform(.05,.95,(180,3));y=(X[:,0]+.4*X[:,1]>.7).astype(int)
    # Change concept in stream portion only; separate fixed probes for audit and paired performance.
    y[100:120]=(X[100:120,1]>.5).astype(int)
    Xprobe=X[120:];yp=y[120:];ref_id='synthetic hold-out SHA256 '+hashlib.sha256(Xprobe.tobytes()+yp.tobytes()).hexdigest()
    specs=[(IEFNN(max_rules=6),'IEFS IEFNN'),(ENFSUni0(3,2,max_rules=6,bootstrap=0),'IEFS ENFS-Uni0'),(EFNNNullUni(gamma=3),'IEFS EFNN-NullUni'),(ESODAFNN(n_trials=4,bootstrap=4,architecture=('AND','linear'),regularize=False),'IEFS ESODA-FNN'),(EFNNAct(3,max_rules=6,neuron='OR'),'IEFS EFNN-Act'),(EFNNGen(3),'HEFS EFNN-Gen'),(EFNCU(3),'HEFS EFNC-U'),(EFNCExp(3),'HEFS EFNC-Exp')]
    reg=register_iefs_adapters();pending=[];records=[]
    for model,name in specs:
        h=name.startswith('HEFS');kind=type(model).__name__;ys=2*y-1 if kind=='ESODAFNN' else y
        if h and kind=='EFNCExp':model.add_expert_rule(center=[.8,.18,.5],sigma=[.13,.13,.3],weights=[1,1,0],label=1,connector='AND')
        model.fit(X[:80],ys[:80]);ad=ModelAdapter(model,registry=reg if h else None)
        # Do not assert uninterrupted native IDs for HEFS EFNC-Exp (SODA IDs may reappear).
        persistent=kind!='EFNCExp';version=hefs.__version__ if h else iefs.__version__
        hist=[];capture=[];pred_count=0;score_count=0
        for step in (80,100,120):
            if step>80:
                for i in range(step-20,step):
                    if kind=='EFNNAct':model.step(X[i],lambda x,i=i:int(ys[i]))
                    elif kind in ('EFNCU','EFNCExp'):model.learn_one(X[i],int(ys[i]),.05)
                    else:model.learn_one(X[i],int(ys[i]))
            a=capture_iefs(model,adapter=ad,domain=((0.,1.),)*3,model_id=name,coordinate_system='fixed normalized synthetic 3d',reference_id=ref_id,X_reference=Xprobe,native_predict=model.predict_one,version=version,evolving=True,persistent_ids=persistent,with_inventory=True)
            if persistent:hist.append(TimedSnapshot(step,a.snapshot))
            base=ad.snapshot()
            for x in Xprobe:
                e=base.explain(x)
                if h:
                    sc=model.score(x);score=[-sc,sc]
                elif kind=='IEFNN':score=model.explain_one(x)['scores']
                elif kind=='ENFS_Uni0_Revised':score=model._forward_scores(x)
                elif kind=='ESODAFNN':sc=model.explain_one(x)['latent_score'];score=[-sc,sc]
                else:score=model.scores(x)
                np.testing.assert_allclose(e['scores'],score,atol=1e-8,rtol=1e-8)
                score_count+=1
            assert a.fidelity.native==a.fidelity.extracted,(name,step)
            pred_count+=len(Xprobe)
            r=audit(replace(a,history=tuple(hist)),policy=POLICY);assert r.statistics['counts']['ERROR']==0,(name,step,r.summary(print_output=False));assert r.by_id('rules.extraction_fidelity').status is Status.PASS;assert r.by_id('leite.index').status is Status.MEASURED
            expected={'IEFNN':10,'ENFS_Uni0_Revised':15,'EFNNNullUni':9,'ESODAFNN':11,'EFNNAct':18,'EFNNGen':17,'EFNCU':17,'EFNCExp':17}[kind]
            assert all(v==expected for v in a.granules.parameter_counts),(kind,a.granules.parameter_counts)
            capture.append({'step':step,'rules':len(a.snapshot.rules),'prediction_fidelity':r.by_id('rules.extraction_fidelity').value,'projected_completeness':r.by_id('partition.completeness').value,'empirical_min_firing':r.by_id('rules.completeness').value,'weighted_change':r.by_id('temporal.weighted_change').value,'leite_status':r.by_id('leite.index').status.value,'leite_index':r.by_id('leite.index').value,'equilibrium':r.by_id('leite.index').details.get('equilibrium'),'mean_parameters':r.by_id('leite.index').details.get('mean_parameters'),'parameter_counts':r.by_id('leite.index').details.get('parameter_counts'),'count_breakdown':r.by_id('leite.index').details.get('count_breakdown'),'shared_count_breakdown':r.by_id('leite.index').details.get('shared_count_breakdown')})
        accuracy=float(np.mean(np.asarray(a.fidelity.native)==ys[120:]))
        final=replace(a,history=tuple(hist));pending.append((name,final,accuracy));records.append({'model':name,'version':version,'probe_predictions':pred_count,'native_score_comparisons':score_count,'final_accuracy':accuracy,'snapshots':capture,'identity_declared_persistent':persistent})
        print(name, 'predictions',pred_count,'scores',score_count,'final rules',len(a.snapshot.rules),flush=True)
    # Reference selected in advance: IEFNN; all hold-out accuracies are matched.
    ref_name,ref,refacc=pending[0];reports=[]
    for name,a,acc in pending:
        if name!=ref_name:a=replace(a,performance=PerformanceComparison(ref_name,len(ref.snapshot.rules),acc,refacc,ref_id,'Same synthetic held-out samples and labels, final snapshots; no tuning on probes'))
        r=audit(a,policy=POLICY);assert r.statistics['counts']['ERROR']==0;reports.append(r)
        slug=name.lower().replace(' ','_');r.export_html(OUT/(slug+'.html'));r.export_json(OUT/(slug+'.json'))
    matrix=ComparisonMatrix(tuple(reports));matrix.export_html(OUT/'comparison.html');matrix.export_csv(OUT/'comparison.csv');matrix.export_latex(OUT/'comparison.tex');matrix.export_json(OUT/'comparison.json')
    out={'iefs_version':iefs.__version__,'hefs_version':hefs.__version__,'seed':42,'reference_id':ref_id,'models':records,'total_predictions':sum(x['probe_predictions'] for x in records),'total_score_comparisons':sum(x['native_score_comparisons'] for x in records),'inventory_checks':sum(len(x['snapshots']) for x in records),'note':'Synthetic data. Leite kernel uses inspected local-state count convention and untruncated diagonal ellipsoid surrogate; not exact native activation volumes or total model size. No human validation. Class scores are not confidences.'}
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k!='models'},indent=2));return out
if __name__=='__main__':run()
