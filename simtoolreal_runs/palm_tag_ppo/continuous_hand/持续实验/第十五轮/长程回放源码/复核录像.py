import json
from pathlib import Path
import subprocess
import sys
import time

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
dest='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
for cohort in ['tightA','wideA','tightB','wideB']:
    stem='fusion_padend15_'+cohort
    while True:
        try:
            subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                            '--include='+stem+'.json','--include='+stem+'_successful_replay.npz',
                            '--exclude=*',dest,str(folder)+'/'],check=True,timeout=300)
            report=folder/(stem+'.json')
            if report.exists():
                n=sum(next(r['passed'] for r in json.loads(report.read_text())['rows'] if r['condition']=='cycle_1'))
                if n==0 or (folder/(stem+'_successful_replay.npz')).exists():
                    break
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as ex:
            print(ex,flush=True)
        time.sleep(55)
    out=folder/('三分钟指腹避掌_'+cohort)
    out.mkdir(exist_ok=True)
    if not n:
        (out/'全组间隙.json').write_text(json.dumps(dict(n=json.loads(report.read_text())['n'],cohort_passed=0,all_frames_above_1mm=0)))
        continue
    source=folder/(stem+'_successful_replay.npz')
    subprocess.run([sys.executable,str(root/'palm_mesh_review.py'),str(source)],check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('选择避掌样本.py')),str(folder/stem),str(out)],check=True)
    if (out/'避掌轨迹.npz').exists():
        subprocess.run([sys.executable,str(root/'replay.py'),str(out/'避掌轨迹.npz')],check=True)
        subprocess.run(['ffmpeg','-v','error','-i',str(out/'连续拨动180秒.mp4'),'-f','null','-'],check=True)
