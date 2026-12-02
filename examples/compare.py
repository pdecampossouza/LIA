from dataclasses import asdict
import json
from pathlib import Path
import os
from lia.leite import evaluate, rectangle_volume, gaussian_2sigma_volume

cases={
 'balanced_boxes': [rectangle_volume([0,0],[.2,.2])]*3,
 'unbalanced_boxes': [rectangle_volume([0,0],[.1,.1]),rectangle_volume([0,0],[.2,.2]),rectangle_volume([0,0],[.5,.5])],
 'all_points': [0,0,0],
 'balanced_gaussian_2sigma': [gaussian_2sigma_volume([.1,.1])]*3,
}
report={}
for name,vols in cases.items():
    r=evaluate(vols,[2]*3,[3]*3,ambient_dimension=2,
        counting_convention='Synthetic example: 3 declared local scalars per granule; not a trained-model count',
        volume_convention='Unclipped 2-sigma ellipse' if 'gaussian' in name else 'Normalized box volumes')
    report[name]={'volumes':vols,**asdict(r)}
    print(f'{name:30} II={r.index:.8f} E={r.equilibrium:.8f} C={r.complexity_factor:.8f}')
path=Path(os.environ.get('LIA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'results'))/'controlled_examples.json'
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(report,indent=2),encoding='utf-8')
