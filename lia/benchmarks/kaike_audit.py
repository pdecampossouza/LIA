"""Run actual external models; no substitutes. Optional dependencies required.
Default: one seed / clustered stream (8 runs). --full: three seeds / two data
sources per task (48 runs). All failures are retained and make exit status 1.
"""
import argparse,copy,csv,hashlib,importlib.metadata as md,json,os,platform,sys,traceback,warnings
from pathlib import Path
import numpy as np
import iefs
from lia import audit,Policy,ComparisonMatrix,compare_jj,capture_kaike
from lia.kaike import require_reviewed_model,UPSTREAM_VERSION


GAUSSIAN_COHORT = ('ePL', 'ePL_plus', 'eMG', 'eTS', 'exTS')


def factories(seed):
    from evolvingfuzzysystems.eFS import ePL,ePL_plus,eMG,exTS,eTS,Simpl_eTS,ePL_KRLS_DISCO
    from evolvingfuzzysystems.classification import ENFS_Uni0
    return {'ENFS_Uni0':lambda:ENFS_Uni0(2,2,random_state=seed,max_rules=10),
            'ePL':lambda:ePL(alpha=.01,beta=.5,tau=.01,lambda1=.99,sigma=.15),
            'ePL_plus':lambda:ePL_plus(alpha=.01,beta=.5,tau=.01,lambda1=.99,e_utility=0.,sigma=.15),
            'eMG':lambda:eMG(alpha=.002,sigma=.02,omega=100), 'exTS':lambda:exTS(mu=.8),
            'eTS':lambda:eTS(r=.01),'Simpl_eTS':lambda:Simpl_eTS(r=.05,epsilon=.001),
            'ePL_KRLS_DISCO':lambda:ePL_KRLS_DISCO(alpha=.01,beta=.5,tau=.01,sigma=.25,e_utility=0.)}


def make_data(dataset,seed,task):
    rng=np.random.default_rng(seed)
    if dataset=='clustered_stream':
        X=np.clip(np.r_[rng.normal(.07,.012,(25,2)),rng.normal(.9,.013,(35,2)),rng.normal(.5,.015,(35,2)),rng.normal(.07,.012,(25,2))],0.,1.)
        z=np.where(X[:,0]<.3,.15,np.where(X[:,0]>.7,.9,.45))+.03*X[:,1]
        Xp=np.clip(np.r_[rng.normal(.07,.012,(15,2)),rng.normal(.5,.015,(15,2)),rng.normal(.9,.013,(15,2))],0,1)
        zp=np.where(Xp[:,0]<.3,.15,np.where(Xp[:,0]>.7,.9,.45))+.03*Xp[:,1]
        y=(z>.5).astype(int) if task=='classification' else z;yp=(zp>.5).astype(int) if task=='classification' else zp
        return X,y,Xp,yp,15,1.,'synthetic clustered stream; fixed target function; independent held-out probes; no drift claim'
    from sklearn.datasets import load_diabetes,load_breast_cancer
    ds=load_diabetes(scaled=False) if task=='regression' else load_breast_cancer();p=rng.permutation(len(ds.data))[:165]
    cols=[2,3] if task=='regression' else [0,1];raw=ds.data[p][:,cols];y=ds.target[p];warm=30
    lo=raw[:warm].min(0);hi=raw[:warm].max(0)
    if np.any(hi<=lo):raise ValueError('Constant warm-up feature')
    x=np.clip((raw-lo)/(hi-lo),0.,1.);scale=1.
    if task=='regression':
        ylo=float(y[:warm].min());scale=float(np.ptp(y[:warm]));y=(y-ylo)/scale
    return x[:120],y[:120],x[120:],y[120:],warm,scale,('Diabetes BMI/blood pressure' if task=='regression' else 'Wisconsin Diagnostic Breast Cancer mean radius/texture')+'; shuffled static benchmark, 120 stream samples + 45 held-out probes; warm-up-only scaling; input clipping; no clinical deployment'


def run_one(name,factory,dataset,seed,out):
    task='classification' if name=='ENFS_Uni0' else 'regression';X,y,Xp,yp,warm,scale,description=make_data(dataset,seed,task)
    model=factory();_,source=require_reviewed_model(model);ref='fixed probes SHA256 '+hashlib.sha256(Xp.tobytes()+yp.tobytes()).hexdigest()
    runid=f'{dataset}-{task}-seed{seed}-{name}';p=out/runid;p.mkdir(parents=True,exist_ok=True)
    model.fit(X[:warm].copy(),y[:warm].copy());ad=iefs.ModelAdapter(model);preds=[];captures=[];report=None;compat=None;last_cap=None
    def capture(step):
        nonlocal report,compat,last_cap
        cap=capture_kaike(model,Xp,reference_id=ref,model_id=runid,coordinate_system=f'{dataset}-{task}-seed{seed}: fixed warm-up normalized inputs',adapter=ad)
        report=audit(cap.audit_input,policy=Policy(epsilon=.135,target_range=1. if task=='regression' else None,threshold_origin='Illustrative thesis/Lughofer epsilon; fixed warm-up target range'))
        if report.statistics['counts']['ERROR']:raise AssertionError(report.summary(print_output=False))
        if report.by_id('rules.extraction_fidelity').status.value!='PASS':raise AssertionError('Prediction fidelity was not passed')
        last_cap=cap;compat=cap.compatibility;raw=report.by_id('leite.index');rec={'step':step,'rules':len(cap.audit_input.snapshot.rules),'jj':raw.value,'jj_status':raw.status.value,'jj_message':raw.message,'inventory':cap.inventory,'validation':cap.validation,'source':cap.source,'statistics':report.statistics}
        captures.append(rec);report.export_json(p/f'step_{step:03d}.json');compat.export_json(p/f'compat_step_{step:03d}.json')
        return cap
    capture(warm)
    for i in range(warm,len(X)):
        x=X[i].copy();native=copy.deepcopy(model)
        if task=='classification':
            prediction=native.predict_one(x);model.learn_one(x,int(y[i]))
        else:
            prediction=native.predict(x.reshape(1,-1))[0];before=int(model.k);size=np.asarray(model.y_pred_training).size
            model.evolve(x.reshape(1,-1),y[i:i+1].copy())
            if model.k!=before+1 or np.asarray(model.y_pred_training).size!=size+1:raise AssertionError('Missing or duplicated online update')
        pred=float(np.asarray(prediction).item())
        if not np.isfinite(pred):raise ValueError('Nonfinite prequential prediction')
        preds.append(pred)
        if i+1 in (60,len(X)):capture(i+1)
    report.export_html(p/'passport.html');report.export_csv(p/'passport.csv');report.export_latex(p/'passport.tex');compat.export_html(p/'compatibility.html');compat.export_csv(p/'compatibility.csv')
    with (p/'prequential.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['step','target','prediction']);w.writerows((i+1,float(t),z) for i,(t,z) in enumerate(zip(y[warm:],preds),warm))
    m=float(np.mean(np.asarray(preds)==y[warm:])) if task=='classification' else float(np.sqrt(np.mean((np.asarray(preds)-y[warm:])**2))*scale)
    held=np.asarray(last_cap.audit_input.fidelity.native);held_value=float(np.mean(held==yp)) if task=='classification' else float(np.sqrt(np.mean((held-yp)**2))*scale)
    result={'model':name,'task':task,'dataset':dataset,'seed':seed,'status':'PASS','run_id':runid,'protocol':description,'reference_id':ref,'prequential_metric':'accuracy' if task=='classification' else 'rmse_original_target_units','prequential_value':m,'heldout_value':held_value,'online_updates':len(preds),'final_rules':captures[-1]['rules'],'final_jj':captures[-1]['jj'],'final_jj_status':captures[-1]['jj_status'],'captures':captures,'final_report':str(p.relative_to(out)/'passport.html'),'compatibility':str(p.relative_to(out)/'compatibility.html')}
    (p/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');return result,report


def write_paired_table(folder, rows, jj, eligible):
    import html
    relative={} if jj is None else {r.model:r.relative for r in jj.rows}
    data=[]
    for r in rows:
        name=r['model'];v=relative.get(r.get('run_id'))
        note='Comparable Gaussian cohort' if name in eligible else ('Cauchy geometry: no comparable JJ' if name=='Simpl_eTS' else 'Compatibility-routed kernel model: no native granule volume')
        if r['status']!='PASS':note='Runtime or representation check failed: '+r.get('error','')
        data.append({'model':name,'status':r['status'],'prequential_RMSE':r.get('prequential_value'),'heldout_RMSE':r.get('heldout_value'),'rules':r.get('final_rules'),'JJ_raw':r.get('final_jj'),'JJ_relative':v,'note':note})
    fields=list(data[0])
    with (folder/'paired_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    esc=lambda x:html.escape('—' if x is None else (f'{x:.6g}' if isinstance(x,float) else str(x)),quote=True)
    body=''.join('<tr>'+''.join('<td>'+esc(r[k])+'</td>' for k in fields)+'</tr>' for r in data)
    (folder/'paired_metrics.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LIA · External benchmark</title><style>body{font:15px/1.5 system-ui;color:#263044;background:#f6f5fa;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}thead{background:#e8e4f2}main{overflow-x:auto}</style><h1>External regression benchmark</h1><p>Prequential and fixed-probe RMSE in original target units; JJ at final state. Normalized only among five predeclared Gaussian models; withheld if incomplete. No cross-seed or cross-dataset normalization.</p><main><table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in fields)+'</tr></thead><tbody>'+body+'</tbody></table></main></html>',encoding='utf-8')

def run(full=False,out=None):
    out=Path(out or Path(os.environ.get('LIA_OUTPUT_ROOT','results_local'))/'kaike_audit');out.mkdir(parents=True,exist_ok=True)
    env={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'iefs':iefs.__version__,'evolvingfuzzysystems':md.version('evolvingfuzzysystems'),'lia':__import__('lia').__version__,'mode':'full' if full else 'smoke'}
    env['numeric_dependencies'] = {name: md.version(name) for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib')}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    if env['iefs']!='0.3.0a2' or env['evolvingfuzzysystems']!=UPSTREAM_VERSION:raise RuntimeError('Install exact external extras')
    # Explicit, version-guarded process-local repair; not activated by LIA imports.
    repair_error=None
    try:
        env['explicit_iefs_compatibility_repair'] = iefs.enable_external_regression_compatibility()
    except Exception as exc:
        repair_error=str(exc);env['repair_error']=traceback.format_exc()
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    warnings.filterwarnings('error',message=r'Conversion of an array with ndim > 0 to a scalar is deprecated.*',category=DeprecationWarning)
    rows=[];cohorts=[]
    for seed in ((7,19,42) if full else (42,)):
        for dataset in (('clustered_stream','shuffled_real') if full else ('clustered_stream',)):
            successful={}
            for name,factory in factories(seed).items():
                try:
                    if repair_error is not None and name!='ENFS_Uni0':raise RuntimeError('Regression preflight blocked: '+repair_error)
                    r,report=run_one(name,factory,dataset,seed,out);successful[name]=report;print('PASS',dataset,seed,name,'JJ',r['final_jj'],flush=True)
                except Exception as exc:
                    r={'model':name,'task':'classification' if name=='ENFS_Uni0' else 'regression','dataset':dataset,'seed':seed,'status':'ERROR','error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'final_jj':None,'final_jj_status':'NOT_EVALUATED'};print('ERROR',dataset,seed,name,exc,flush=True)
                rows.append(r);(out/'runs.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
            # Predeclare the comparable five Gaussian regressor candidates. No
            # Cauchy / kernel or classifier in this denominator. Do not silently
            # rank a partial set if one of the intended five failed.
            gaussian=GAUSSIAN_COHORT;cid=f'{dataset}-regression-seed{seed}-final-gaussian';folder=out/cid;folder.mkdir(exist_ok=True)
            jj=None
            if len([n for n in gaussian if n in successful])==len(gaussian):
                jj=compare_jj([successful[n] for n in gaussian],cohort_id=cid);jj.export_html(folder/'jj_relative.html');jj.export_csv(folder/'jj_relative.csv');jj.export_json(folder/'jj_relative.json');jj.export_latex(folder/'jj_relative.tex');cohorts.append(jj.to_dict())
            else:cohorts.append({'cohort_id':cid,'complete':False,'denominator':None,'missing_models':[n for n in gaussian if n not in successful],'note':'Withheld; intended cohort incomplete'})
            write_paired_table(folder, [r for r in rows if r['dataset']==dataset and r['seed']==seed and r['task']=='regression'],jj,gaussian)
            regs=[successful[n] for n in factories(seed) if n in successful and n!='ENFS_Uni0']
            if regs:
                matrix=ComparisonMatrix(tuple(regs));matrix.export_html(folder/'comparison.html');matrix.export_csv(folder/'comparison.csv');matrix.export_latex(folder/'comparison.tex')
    (out/'cohorts.json').write_text(json.dumps(cohorts,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['dataset','task','seed','model','status','prequential_metric','prequential_value','heldout_value','final_rules','final_jj','final_jj_status','error'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    checks = [capture['validation'] for row in rows for capture in row.get('captures', ())]
    result = {
        'runs': len(rows),
        'passed': sum(row['status'] == 'PASS' for row in rows),
        'errors': sum(row['status'] != 'PASS' for row in rows),
        'online_updates': sum(row.get('online_updates', 0) for row in rows),
        'captures': len(checks),
        'prediction_checks': sum(check['prediction_checks'] for check in checks),
        'activation_checks': sum(check['raw_activation_checks'] for check in checks),
        'fuzzy_firing_checks': sum(check['fuzzy_firing_checks'] for check in checks),
        'routing_compatibility_checks': sum(check['routing_compatibility_checks'] for check in checks),
        'normalized_weight_checks': sum(check['normalized_weight_checks'] for check in checks),
        'score_vector_checks': sum(check['score_vector_checks'] for check in checks),
        'cohorts_normalized': sum(cohort['denominator'] is not None for cohort in cohorts),
        'note': 'PASS indicates successful integration and probe fidelity. Each criterion has its own evidence status.',
    }
    (out/'validation_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True);return 0 if result['errors']==0 else 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    return run(full=args.full, out=args.out)


if __name__ == '__main__':
    raise SystemExit(main())
