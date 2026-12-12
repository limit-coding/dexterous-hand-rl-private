"""Decode mounted-camera pixels with calibrated intrinsics and tag geometry; omit post-drop frames."""
from pathlib import Path
import sys
import json
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root.parent))
from camera import PalmCamera
from increments import sha

def render(lab,save_dir=here,camera_cls=PalmCamera,layout_path=None,square_scale=1.):
    stem=here/('fusion_camearly35_'+lab)
    report=json.loads(stem.with_suffix('.json').read_text())
    n=32
    with np.load(str(stem)+'_hand.npz') as hand,np.load(str(stem)+'_camera.npz') as geom:
        assert str(geom['condition'])=='thumb_high_ring_low' and report['rows'][2]['condition']==str(geom['condition'])
        assert int(geom['seed'])==int(hand['seed'])==report['seed']==dict(A=963417,B=318764)[lab]
        np.testing.assert_array_equal(geom['layout'],hand['layout'])
        ticks=geom['ticks']
        np.testing.assert_array_equal(ticks,np.arange(110,501,5))
        ends=hand['end'][2*n:]
        poses=hand['pose'][ticks-1,2*n:]
        joints=geom['joints']
        assert joints.shape==(79,n,15) and poses.shape==(79,n,7)
    cv2.setNumThreads(1)
    layout=root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json'
    if layout_path is not None:layout=layout_path
    camera=camera_cls(root.parents[2]/'simtoolreal/assets/gmh15',layout)
    camera.square*=square_scale
    measured=np.full_like(poses,np.nan)
    counts=np.zeros(poses.shape[:2],dtype=int)
    alive=(ends<0)|(ticks[:,None]<ends[None,:])
    first=None
    if lab=='A':
        first=Image.new('RGB',(800,660),'#f6f6f2')
        draw=ImageDraw.Draw(first)
        font=ImageFont.truetype('/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf',18)
    try:
        for k,t in enumerate(ticks):
            for j in np.flatnonzero(alive[k]):
                p=poses[k,j]
                rgb=camera.rgb(joints[k,j],p[:3],p[3:])
                fix,found=camera.estimate(rgb)
                if fix is not None:measured[k,j]=fix
                counts[k,j]=len(found)
                if first is not None and j==0 and t in (210,310,410,500):
                    idx=(210,310,410,500).index(t)
                    xy=np.array([idx%2*400,idx//2*330])
                    frame=rgb.copy()
                    for tag,corners in found:
                        cv2.polylines(frame,[corners.astype(np.int32)],True,(40,220,170),3)
                    first.paste(Image.fromarray(frame).resize((400,300)),tuple(xy))
                    draw.text(tuple(xy+[8,300]),f'{t/50:.1f} 秒　'+('读到标签位姿' if fix is not None else '未读到标签位姿'),fill='#253b40',font=font)
            if first is not None and t in (210,310,410,500) and not alive[k,0]:
                idx=(210,310,410,500).index(t)
                draw.text((idx%2*400+20,idx//2*330+145),f'{t/50:.1f} 秒　回合此前已结束',fill='#253b40',font=font)
    finally:
        camera.renderer.close()
    if first is not None:first.save(save_dir/'同一起点掌部画面.jpg',quality=90)
    path=save_dir/(lab+'_标签测量.npz')
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,measured=measured,detected=counts,ticks=ticks,alive=alive,
        hand_sha=sha(Path(str(stem)+'_hand.npz')),camera_sha=sha(Path(str(stem)+'_camera.npz')),
        layout_sha=sha(layout),decoder_sha=sha(root.parent/'camera.py'))
    temp.replace(path)
    print(lab,int(np.isfinite(measured[:,:,0]).sum()),int(alive.sum()),flush=True)
if __name__=='__main__':render(sys.argv[1])
