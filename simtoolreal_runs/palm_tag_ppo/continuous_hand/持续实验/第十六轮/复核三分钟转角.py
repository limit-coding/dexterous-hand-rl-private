from pathlib import Path
import json
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from pad_axial_rotation import check
from pad_video_review import plot

source=folder.parent/'第十五轮'
for cohort in ['tightA','wideA','tightB','wideB']:
    stem='fusion_padend15_'+cohort
    out=source/('三分钟指腹避掌_'+cohort)
    group=out/'全组间隙.json'
    while not group.exists():
        time.sleep(20)
    meta=json.loads(group.read_text())
    if meta['cohort_passed']:
        archive=source/(stem+'_successful_replay.npz')
        stats=check(source/(stem+'.json'),archive)
        (out/'绕固定轴扭转角复核.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    if meta['all_frames_above_1mm']:
        path=out/'避掌轨迹.npz'
        while not path.with_suffix('.json').exists():
            time.sleep(3)
        plot(path)
