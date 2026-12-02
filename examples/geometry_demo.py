"""Closed-form geometry diagnostic; no third-party dependencies."""
from pathlib import Path
import json,os,math
from lia import *
OUT=Path(os.environ.get('LIA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'results'))/'geometry'

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    a=((.04,0.),(0.,.04));b=((.04,.032),(.032,.04));centers=((.3,.3),(.55,.55));rows=[]
    for key,covs in [('equal_diagonal',(a,a)),('unequal_joint',(a,b))]:
        rs=tuple(Rule(f'R{i+1}',tuple(Term(j,'projected_gaussian',(c[j],.2),f'F{j}-R{i+1}') for j in range(2)),Consequent('affine',(.1,.2,.3)),'JOINT_GAUSSIAN','full covariance',cov) for i,(c,cov) in enumerate(zip(centers,covs)))
        s=Snapshot(key,rs,((0.,1.),)*2,'normalized geometry test',task='regression',evolving=False)
        g=gaussian_inventory(s,{r.id:(CountGroup('fixed diagnostic count',8,'held equal by design'),) for r in rs},counting_convention='fixed synthetic counts to isolate geometry')
        r=audit(AuditInput(s,granules=g.evidence(s)),policy=Policy(epsilon=.135,target_range=1.));le=r.by_id('leite.index')
        assert r.statistics['counts']['ERROR']==0
        rows.append(dict(case=key,centers=centers,covariances=covs,volumes=le.details['volumes'],equilibrium=le.details['equilibrium'],index=le.value,projected_completeness=r.by_id('partition.completeness').value,center_cross=r.by_id('rules.center_cross').value))
        r.export_html(OUT/(key+'.html'));r.export_json(OUT/(key+'.json'))
    assert math.isclose(rows[1]['volumes'][1]/rows[0]['volumes'][1],.6,rel_tol=1e-12)
    assert rows[0]['projected_completeness']==rows[1]['projected_completeness']
    assert rows[1]['index']<rows[0]['index']
    (OUT/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
    return rows
if __name__=='__main__':run()
