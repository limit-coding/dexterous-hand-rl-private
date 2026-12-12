from pathlib import Path
import json
import subprocess
import time
import numpy as np

folder=Path(__file__).resolve().parent
remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
datasets=[]
for label,seed in [('A',415827),('B',863519)]:
    stem='fusion_padsweep20_'+label
    path=folder/(stem+'_paired_speed.json')
    while not path.exists():
        try:
            cmd=(f'cd ~/{remote} && source surface19_src/env.sh && test -s run/{stem}_gates.json '
                 f'&& (test -s run/{path.name} || python padtrain22_src/speed_pairs.py run/{stem}.json)')
            state=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','3090',cmd],timeout=100)
            if state.returncode==0:
                subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',
                                f'3090:{remote}/run/{path.name}',str(folder)+'/'],check=True,timeout=100)
        except subprocess.SubprocessError as exc:
            print(exc,flush=True)
        if not path.exists():
            time.sleep(45)
    data=json.loads(path.read_text())
    assert data['seed']==seed and data['starts']==96
    datasets.append(data)
out=dict(seeds=[d['seed'] for d in datasets], paired_by_seed=[len(d['trials']) for d in datasets],
         periods=datasets[0]['periods'], results={})
for condition in datasets[0]['rows']:
    rows=[row for d in datasets for row in d['rows'][condition]]
    out['results'][condition]=[{m:float(np.median([r[i][m] for r in rows])) for m in rows[0][i]}
                               for i in range(3)]
(folder/'摩擦配对转速两批.json').write_text(json.dumps(out,indent=2,allow_nan=False))
