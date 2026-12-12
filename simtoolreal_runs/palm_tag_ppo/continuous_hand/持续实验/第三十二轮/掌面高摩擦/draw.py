import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mujoco as mj
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
from palm_mesh_review import fixed_geometry
font='/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':11,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False})
with np.load(here/'fusion_quiet32_example.npz') as z:
    p,at,drop=z['pose'],float(z['at']),z['first_drop']
    seed,j=int(z['seed']),int(z['trial'])
lab={569381:'A',739214:'B'}[seed]
r=json.loads((here.parents[1]/'第三十一轮'/('fusion_friction31_'+lab+'.json')).read_text())
model,data,geoms,cube,qa=fixed_geometry()
fig,ax=plt.subplots(2,1,figsize=(8,4.8),height_ratios=[1.25,1],layout='constrained')
colors=['#a85d25','#007463']
labels=['正常掌面摩擦','掌面零摩擦']
values=[]
for i in range(2):
    steps=3000 if drop[i]<0 else int(drop[i])-1
    rot=Rotation.from_quat(np.vstack(([0,0,0,1],p[:steps,i,3:])))
    turns=np.r_[0.,np.cumsum((rot[1:]*rot[:-1].inv()).as_rotvec()[:,0])/(2*np.pi)]
    seconds=np.arange(len(turns))/50
    row=r['rows'][i+1]
    if drop[i]<0:np.testing.assert_allclose(turns[-1],row['turns'][j],atol=.003)
    ax[0].plot(seconds,turns,color=colors[i],lw=2,label=labels[i])
    gap=[]
    t=np.arange(1,steps+1)/50
    idx=np.flatnonzero((t>=at-4)&(t<=at+6))
    for k in idx:
        v=p[k,i]
        data.qpos[qa:qa+7]=v[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(model,data)
        gap.append(min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms)*1000)
    ax[1].plot(t[idx],gap,color=colors[i],lw=1.5)
    values.append(dict(arm=row['condition'],turns=row['turns'][j],passed=row['passed'][j],drop_tick=int(drop[i])))
for a in ax:
    a.axvspan(at,at+2,color='#d4b25a',alpha=.24,lw=0)
    a.grid(axis='y',alpha=.18)
ax[0].legend(frameon=False,loc='upper left')
ax[0].set(xlim=(0,60),ylabel='累计净转（圈）')
ax[1].axhline(1,color='#757575',ls=':',lw=1)
ax[1].set(xlim=(at-4,at+6),ylabel='方块到掌体或相机壳\n的最小间隙（mm）',xlabel='仿真时间（秒）')
ax[0].set_title('同一起点，正常摩擦组在 25.5 秒后出现持续两秒的近乎静止',loc='left',fontsize=14)
ax[1].set_title('黄色区间放大',loc='left',fontsize=11)
fig.savefig(here.parent/'相同起点的近掌停顿.png',dpi=160)
(here/'示例核验.json').write_text(json.dumps(dict(seed=seed,trial=j,start_s=at,arms=values),indent=2))
print(values)
