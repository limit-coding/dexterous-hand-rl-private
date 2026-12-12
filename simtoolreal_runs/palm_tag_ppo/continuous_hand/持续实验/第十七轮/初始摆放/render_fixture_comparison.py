"""Compare actual reset geometry with fixed camera scale and a per-finger distance table."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from replay import PalmCamera,external_frame


def render(design,output):
    data=json.loads(design.read_text())
    root=Path(__file__).resolve().parents[3]
    cam=PalmCamera(root/'simtoolreal/assets/gmh15',root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    cam.external.lookat[:]=[.004,.132,.285]
    cam.external.distance,cam.external.azimuth,cam.external.elevation=.25,20,-37
    ft=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if ft.exists():
        font_manager.fontManager.addfont(str(ft))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=ft).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,4,figsize=(11,4.45),gridspec_kw={'height_ratios':[2.4,1]},layout='constrained')
    fingers=['thumb','index','middle','ring','pinky']
    labels=['拇','食','中','无名','小']
    for i,r in enumerate(data['rows']):
        p=np.r_[np.array(data['nominal_xyz_m'])+np.array(r['shift_mm'])*.001,[0,0,0,1]]
        img=external_frame(cam,np.array(data['joints_rad']),p)
        axs[0,i].imshow(img);axs[0,i].axis('off')
        minimum=r['minimum_mm']
        name='原起点' if i==0 else f'候选 {i}'
        axs[0,i].set_title(f'{name}　{minimum:+.2f} mm',fontsize=11)
        vals=[min(v for k,v in r['gaps_mm'].items() if k.startswith('right_'+f+'_') and 'camera' not in k) for f in fingers]
        ax=axs[1,i]
        ax.axhline(0,color='#444',linewidth=.8)
        ax.bar(labels,vals,color=['#ba624a' if v<0 else '#2c7782' for v in vals])
        ax.set_ylim(-1.2,4.2)
        ax.set_yticks([-1,0,1,2,3,4])
        ax.tick_params(labelsize=8)
        if i==0:
            ax.set_ylabel('最近间隙 / mm',fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
    cam.renderer.close()
    fig.suptitle('同一手姿下的 54 mm 方块释放位置',fontsize=16)
    fig.savefig(output,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('design',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    render(a.design,a.output)
