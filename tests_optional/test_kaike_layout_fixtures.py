"""Synthetic layout fixtures, not upstream learners. Requires NumPy and IEFS.
Validates the audited data contract against IEFS's actual external extractor.
No fixture is used in the real benchmark or installed in a real upstream module.
"""
import unittest
from types import SimpleNamespace
from math import exp
import numpy as np
from iefs.external import snapshot_upstream
from iefs import ModelAdapter
from lia import audit,Policy,from_iefs_base,assess_compatibility
from lia.kaike import _inventory,LAYOUTS
from dataclasses import replace

X=np.array([[.2,.3],[.55,.65],[.8,.7]])

def fixture(kind):
    m=type(kind,(),{})();m.sigma=.2;m.alpha=4.;m.r=.5;m.w=6
    cs=[np.array([.25,.35]),np.array([.75,.65])];coefs=[np.array([.1,.4,.5]),np.array([.5,-.2,.1])];d=2
    if kind=='ENFS_Uni0':
        m.rules=[SimpleNamespace(center=c,sigma=.2,support=3,w=np.array([.4,.8]),g1=.2,g2=.8,z=.5,class_counts=np.array([1.,2.])) for c in cs];m.n_classes=2;m.W=np.array([[.1,.2],[.4,.6],[.9,.2]]);m.P=np.eye(3);m.global_mean=np.mean(cs,axis=0);m.global_X=.7;m.K=6
        return m,cs,coefs
    rows=[]
    for i,(c,b) in enumerate(zip(cs,coefs)):
        col=c[:,None];coef=b[:,None];z=np.r_[c,.4][:,None];P=np.eye(3)
        if kind=='ePL':row=[col,P,coef,.1,.9,1.,3.,.5,.4]
        elif kind=='ePL_plus':row=[col,P,coef,.1,.9,1.,3.,.5,2.,.7,np.array([[.2],[.3],[.4]]),2.,z,np.ones((3,1)),np.ones((3,1))*.2,.4]
        elif kind=='eMG':row=[c[None,:],.1,.9,3.,np.array([[.04,.01],[.01,.09]]),np.array([1.,0.]),coef,P,.5]
        elif kind in ('eTS','Simpl_eTS'):row=[z,col,P,coef,.1,1.,3.,.4,.5]
        elif kind=='exTS':row=[z,col,P,coef,.1,1.,3.,np.ones((2,1)),.4,.5,np.array([[.2],[.3]]),np.ones((2,1))*.1,np.ones((2,1))]
        else:row=[col,np.column_stack([c,c+.05]),.2,np.eye(2),np.eye(2),np.array([[.4],[.2]]),.1,.7,1.,3.,1.,.8,col-.05,.4,.5]
        rows.append(row)
    m.parameters_list=rows;return m,cs,coefs

class Fixtures(unittest.TestCase):
    def test_all_regression_layouts_and_classifier(self):
        for kind in ('ENFS_Uni0',*LAYOUTS):
            with self.subTest(model=kind):
                m,cs,coef=fixture(kind);base=snapshot_upstream(ModelAdapter(m),m)
                a=from_iefs_base(base,domain=((0.,1.),)*2,model_id=kind,coordinate_system='fixture unit cube',reference_id='fixture probes',X_reference=X)
                inv,details=_inventory(m,base,a.snapshot,kind)
                self.assertEqual(len(details['rule_counts']),2)
                self.assertTrue(all(v>0 for v in details['rule_counts'].values()))
                # Independently calculate activation and output values, using
                # published mathematical layouts, not base.explain itself.
                expected=[]
                for x in X:
                    rr=[]
                    for c in cs:
                        if kind=='eMG':z=x-c;v=exp(-.5*float(z@np.linalg.solve(np.array([[.04,.01],[.01,.09]]),z)))
                        elif kind=='Simpl_eTS':v=float(np.prod(1/(1+((x-c)/.25)**2)))
                        elif kind=='ePL_KRLS_DISCO':v=(1-np.linalg.norm(x-c)/2)*((np.corrcoef(c,x)[0,1]+1)/2)
                        elif kind=='ENFS_Uni0':v=float(np.exp(-.5*((x-c)/.2)**2)@np.array([.4,.8])/1.2)
                        else:
                            width=np.array([.2,.3]) if kind in ('ePL_plus','exTS') else (1/np.sqrt(8.) if kind=='eTS' else .2)
                            v=float(np.exp(-.5*np.sum(((x-c)/width)**2)))
                        rr.append(v)
                    expected.append(rr)
                    if kind=='ENFS_Uni0':pred=int(np.argmax(m.W[0]+(np.array(rr)/sum(rr))@m.W[1:]))
                    elif kind=='ePL_KRLS_DISCO':
                        c=cs[int(np.argmax(rr))];pred=.4*exp(-np.sum((x-c)**2)/(2*.2**2))+.2*exp(-np.sum((x-(c+.05))**2)/(2*.2**2))
                    else:pred=sum(v*(b[0]+x@b[1:]) for v,b in zip(rr,coef))/sum(rr)
                    self.assertAlmostEqual(base.explain(x)['prediction'],pred,places=11)
                np.testing.assert_allclose(base.raw(X),expected,rtol=1e-12,atol=1e-12)
                if kind in ('Simpl_eTS','ePL_KRLS_DISCO'):self.assertIsNone(inv)
                else:
                    self.assertIsNotNone(inv);a=replace(a,granules=inv.evidence(a.snapshot))
                rep=audit(a,policy=Policy(epsilon=.135,target_range=1.));self.assertEqual(rep.statistics['counts']['ERROR'],0)
                self.assertEqual(rep.by_id('leite.index').status.value,'UNKNOWN' if inv is None else 'MEASURED')
                self.assertEqual(len(assess_compatibility(a).capabilities),16)

if __name__=='__main__':unittest.main()
