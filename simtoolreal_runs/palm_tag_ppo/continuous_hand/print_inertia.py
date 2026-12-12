"""Estimate cube mass moments from in-object extrusion in the project's sliced toolpath."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def estimate(gcode,report,dest):
    summary=json.loads(report.read_text())['sliced_plates'][0]
    obj,=summary['objects']
    bbox=obj['bbox']
    origin=np.array([bbox[k] for k in ('x','y','z')])
    sizes=np.array([bbox[k] for k in ('width','depth','height')])
    np.testing.assert_allclose(sizes,[54.,54.,54.])
    center=origin+sizes/2
    expected=sum(item['main_used_g'] for item in summary['filaments'])
    density=1.27
    diameter=1.75
    mass_per_mm=np.pi*(diameter/2)**2*density/1000.
    pos=np.zeros(3)
    relative=False
    relative_e=False
    feature=''
    layer=0.
    height=.2
    segments=[]
    allowed={'Outer wall','Inner wall','Gap infill','Internal solid infill','Sparse infill','Bottom surface',
             'Top surface','Bridge','Floating vertical shell'}
    move=re.compile(r'^\s*(G0|G1|G2|G3)\s+(.*)$')
    axis=re.compile(r'([XYZIJE])\s*(-?(?:\d+(?:\.\d*)?|\.\d+))')
    with gcode.open() as fp:
        for line in fp:
            if line.startswith('; FEATURE:'):
                feature=line.split(':',1)[1].strip()
            elif line.startswith('; Z_HEIGHT:'):
                layer=float(line.split(':',1)[1])
            elif line.startswith('; LAYER_HEIGHT:'):
                height=float(line.split(':',1)[1])
            code=line.split(';',1)[0].strip()
            if code in ('G90','G91'):
                relative=code=='G91'
            if code in ('M82','M83'):
                relative_e=code=='M83'
            match=move.match(code)
            if not match:
                continue
            cmd,args=match.groups()
            v={name:float(value) for name,value in axis.findall(args)}
            prev=pos.copy()
            for j,name in enumerate('XYZ'):
                if name in v:
                    pos[j]=v[name]+(prev[j] if relative else 0.)
            if feature not in allowed or v.get('E',0.)<=0 or not ('X' in v or 'Y' in v):
                continue
            if not all(np.all((p[:2]>=origin[:2]-.01)&(p[:2]<=origin[:2]+sizes[:2]+.01)) for p in (prev,pos)):
                continue
            assert relative_e and not relative and 0<layer<=54.001
            a,b=(p[:2].copy() for p in (prev,pos))
            path=[a,b]
            if cmd in ('G2','G3'):
                c=a+np.array([v['I'],v['J']])
                ra,rb=a-c,b-c
                theta=np.arctan2(ra[1],ra[0]);end=np.arctan2(rb[1],rb[0])
                sweep=(end-theta)%(2*np.pi) if cmd=='G3' else -((theta-end)%(2*np.pi))
                if np.allclose(a,b): sweep=2*np.pi if cmd=='G3' else -2*np.pi
                radius=np.linalg.norm(ra)
                assert abs(radius-np.linalg.norm(rb))<.10
                ang=theta+np.linspace(0.,sweep,max(2,1+int(np.ceil(abs(sweep)*radius/.25))))
                path=c+radius*np.column_stack((np.cos(ang),np.sin(ang)))
            for x,y in zip(path[:-1],path[1:]):
                z=layer-height/2
                segments.append([*(x-center[:2]),z-center[2],*(y-center[:2]),z-center[2],
                                 v['E']*mass_per_mm/(len(path)-1)])
    values=np.asarray(segments)
    a,b,m=values[:,:3],values[:,3:6],values[:,6]
    mid=(a+b)/2
    mass=m.sum()
    com=np.average(mid,axis=0,weights=m)
    u,v=mid-com,b-a
    scatter=(u*m[:,None]).T@u + (v*m[:,None]).T@v/12.
    inertia=(np.eye(3)*scatter.trace()-scatter)*1.e-9
    uniform=mass*.001*(.054**2)/6.
    result=dict(slicer_mass_g=expected,path_mass_g=mass,density_g_cm3=density,filament_diameter_mm=diameter,
                com_from_geometric_center_mm=com.tolist(),inertia_kg_m2=inertia.tolist(),
                principal_ratios_to_uniform=(np.linalg.eigvalsh(inertia)/uniform).tolist(),
                diag_ratios_to_uniform=(inertia.diagonal()/uniform).tolist(),
                gcode_sha256=hashlib.sha256(gcode.read_bytes()).hexdigest(),segments=len(m))
    print(result)
    assert abs(mass-expected)/expected<.015
    assert np.all(np.abs(com)<1.) and np.all(np.linalg.eigvalsh(inertia)>0)
    dest.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('gcode','summary','dest'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    estimate(args.gcode,args.summary,args.dest)
