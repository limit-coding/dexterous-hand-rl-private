"""Compare a 24-mm black edge to the archived 36-mm edge on identical frames of the unchanged 54-mm cube."""
import json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from render import render,root,here
from evaluate import pool

out=here/'24毫米标签'
out.mkdir(exist_ok=True)
def prepare():
    original=root.parent
    tree=ET.parse(original/'camera_scene.xml')
    box=tree.find(".//body[@name='cube']")
    custom=0
    for geom in box.findall('geom'):
        if geom.get('contype')!='0':continue
        assert geom.get('conaffinity')=='0'
        pos=np.fromstring(geom.get('pos'),sep=' ')
        direction=np.fromstring(geom.get('xyaxes'),sep=' ').reshape(2,3)
        n=np.cross(*direction)
        height=pos@n
        np.testing.assert_allclose(height,.02705,atol=1.e-8)
        s=np.fromstring(geom.get('size'),sep=' ')
        s[:2]*=2/3
        center=height*n+(pos-height*n)*2/3
        geom.set('size',' '.join(map(str,s)))
        geom.set('pos',' '.join(map(str,center)))
        custom+=1
    assert custom==274
    tree.write(out/'camera_scene.xml',encoding='unicode')
    shutil.copyfile(original/'camera.py',out/'camera.py')
    spec=spec_from_file_location('gmh15_smaller_visual_target',out/'camera.py')
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    layout=root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json'
    meta=json.loads(layout.read_text())
    assert meta['black_edge_mm']==36
    meta['black_edge_mm']=24
    for f in meta['faces']:
        center=np.array(f['center'])
        f['TL_TR_BR_BL']=(center+(np.array(f['TL_TR_BR_BL'])-center)*2/3).tolist()
        a=np.array(f['TL_TR_BR_BL'])
        np.testing.assert_allclose(np.linalg.norm(a-np.roll(a,1,axis=0),axis=1),24.)
    path=out/'标签标定24mm.json'
    path.write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    return m.PalmCamera,path

def compare(large=here,small=out):
    rng=np.random.default_rng(716542)
    diff,all_gain=[],{}
    for metric in ('readable_fraction','mean_abs_error_deg','coverage'):
        values=[]
        for lab in 'AB':
            rows=[json.loads((p/('逐窗口_'+lab+'.json')).read_text())['rows'] for p in (large,small)]
            with np.load(large/(lab+'_标签测量.npz')) as b,np.load(small/(lab+'_标签测量.npz')) as s:
                np.testing.assert_array_equal(b['alive'],s['alive'])
                mask=b['alive']
                read=[np.isfinite(doc['measured'][:,:,0]) for doc in (b,s)]
            assert [(r['trial'],r['tick'],r['truth']) for r in rows[0]]==[(r['trial'],r['tick'],r['truth']) for r in rows[1]]
            ids=sorted({r['trial'] for r in rows[0]}) if metric!='readable_fraction' else np.flatnonzero(mask.any(0))
            delta=[]
            for j in ids:
                if metric=='readable_fraction':
                    a,c=[v[:,j].sum()/mask[:,j].sum() for v in read]
                elif metric=='coverage':
                    a,c=[np.mean([r['covered']/20 for r in rr if r['trial']==j]) for rr in rows]
                else:
                    a,c=[np.mean([abs(r['camera_plus_hand']-r['truth']) for r in rr if r['trial']==j]) for rr in rows]
                delta.append(c-a)
            values.append(np.asarray(delta))
        boot=sum(rng.choice(v,(12000,len(v))).sum(1) for v in values)/sum(map(len,values))
        all_gain[metric]=dict(delta_24_minus_36=np.concatenate(values).mean(),ci=np.quantile(boot,[.025,.975]).tolist(),by_seed=[v.mean() for v in values])
    (small/'同期尺寸差.json').write_text(json.dumps(all_gain,indent=2,allow_nan=False))
if __name__=='__main__':
    cls,layout=prepare()
    for lab in 'AB':
        if not (out/(lab+'_标签测量.npz')).exists():
            render(lab,save_dir=out,camera_cls=cls,layout_path=layout,square_scale=2/3)
    pool(out)
    compare()
