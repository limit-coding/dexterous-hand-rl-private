"""Render both views of the same matched jitter in the baseline and selected release groups."""
import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from replay import PalmCamera,external_frame


def render(path,out):
    root=Path(__file__).resolve().parents[3]
    args=(root/'simtoolreal/assets/gmh15',root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    palm,ext=PalmCamera(*args),PalmCamera(*args)
    ext.external.lookat[:]=[.004,.132,.285]
    ext.external.distance,ext.external.azimuth,ext.external.elevation=.31,20,-37
    with np.load(path) as z:
        trial=int(np.linalg.norm(z['jitter_m'],axis=1).argmin())
        ps,hs=z['pose'][:,trial],z['joints'][:,trial]
    assert len(ps)==2
    font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.4),layout='constrained')
    for i,(p,h) in enumerate(zip(ps,hs)):
        for j,cam in enumerate((ext,palm)):
            image=external_frame(cam,h,p) if cam is ext else cam.rgb(h,p[:3],p[3:])
            fix,found=cam.estimate(image)
            if fix is not None:
                image=image.copy()
                for _,corners in found:
                    cv2.polylines(image,[np.round(corners).astype('int32')],True,(70,230,126),2)
            ax=axes[j,i]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0: ax.set_title(['原起点','新起点（候选 3）'][i])
            if i==0: ax.set_ylabel(['外部相机','掌部相机'][j],fontsize=12)
    palm.renderer.close()
    ext.renderer.close()
    fig.suptitle('方块释放前的两路仿真画面')
    fig.savefig(out,dpi=155)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    render(a.input,a.output)
