"""Make a time-aligned record of cube spin, five held pad readings and palm clearance."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from pad_contact_review import geometry


def inspect(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['force_channel']=='actor_held_five_magnitudes_N'
    m,d,_,_,joint_ids,cube,qadr=geometry()
    geom=[]
    for name in ('right_palm_link','right_index_camera_link_0'):
        ix,=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==m.mesh(name).id))
        geom.append(int(ix))
    with np.load(path) as z:
        pose=z['pose'][:,0]
        force=z['forces'][:,0]
        joints=z['joints'][:,0]
    rotation=Rotation.from_quat(np.vstack([[0,0,0,1],pose[:,3:]]))
    turns=(rotation[1:]*rotation[:-1].inv()).as_rotvec()[:,0].cumsum()/(2*np.pi)
    expected=meta['results'][meta['condition']]['turns'][0]
    assert abs(turns[-1]-expected)<.002
    gap=np.empty((len(pose),2))
    for i,p in enumerate(pose):
        d.qpos[joint_ids]=joints[i]
        d.qpos[qadr:qadr+7]=p[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(m,d)
        gap[i]=[1000*mj.mj_geomDistance(m,d,g,cube,.25,None) for g in geom]
    minimum=gap.min(axis=1)
    out=dict(seed=meta['seed'],trial=meta['original_trial'],frames=len(pose),min_gap_mm=minimum.min(),
             frames_under_1mm=int((minimum<1).sum()),frames_at_or_below_zero=int((minimum<=0).sum()),
             percentiles_mm=np.quantile(minimum,[0,.05,.5,.95,1]).tolist())
    path.with_name('代表回合的掌面间隙.json').write_text(json.dumps(out,indent=2))
    return turns,force,minimum


def plot(path):
    turns,force,gap=inspect(path)
    t=(np.arange(len(turns))+1)*.02
    font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,(spin,touch,palm)=plt.subplots(3,1,figsize=(9.2,5.2),sharex=True,layout='constrained',
                                       gridspec_kw={'height_ratios':[1.15,1.5,.85]})
    fig.suptitle(f'量化指腹与编码器连续拨动 {len(turns)/50:g} 秒',fontsize=15)
    spin.plot(t,turns,color='#186879',linewidth=1.4)
    spin.set_ylabel('净转圈数')
    spin.grid(axis='y',alpha=.2)
    vmax=3.
    im=touch.imshow(force[::5].T,origin='upper',extent=(0,t[-1],4.5,-.5),interpolation='nearest',
                    aspect='auto',vmin=0,vmax=vmax,cmap='magma')
    touch.set_yticks(range(5),['拇指','食指','中指','无名指','小指'])
    fig.colorbar(im,ax=touch,pad=.015,extend='max',label='指腹合力（N）')
    palm.plot(t,gap,color='#39734d',linewidth=.8)
    palm.axhline(1.,color='#ab562a',linestyle='--',linewidth=.9,label='1 mm 间隙')
    palm.set_ylabel('掌面及外壳\n最近距离（mm）')
    palm.set_xlabel('仿真时间（秒）')
    palm.legend(loc='upper right',frameon=False,fontsize=8)
    palm.set_xlim(0,t[-1])
    for ax in (spin,palm):
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(path.with_name('指腹受力与掌面间隙.png'),dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    plot(p.parse_args().path)
