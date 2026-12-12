#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
cd "$(dirname "$0")"
prior="$HOME/simtoolreal-gmh15-3090/sustain60_20261120"
python - <<'PY'
import json
from pathlib import Path
base=json.loads(Path('baseline.json').read_text())[0]
rank=sorted(json.loads(Path('search_result.json').read_text())['rows'],key=lambda r:(r['passed'],-r['drops'],r['median_min_2s_deg']),reverse=True)
best=rank[0]['design']
variants=[base]
for ident in (0,50):
    for scale in (.5,1,1.5):
        variants.append(dict(best,id=ident,pull=[s*scale for s in best['pull']]))
Path('trained_options.json').write_text(json.dumps(variants))
PY
run="$prior/run/runs/00_GMH15CubeV2_measured7_s0"
python evaluate.py "$run/config.yaml" "$prior/checks/28600/model.pth" trained_options.json trained_scores.json --seed 338465 --trials 100
python - <<'PY'
import json
from pathlib import Path
best=max(json.loads(Path('trained_scores.json').read_text())['rows'],key=lambda r:(r['passed'],-r['drops'],r['median_min_2s_deg']))
Path('trained_best.json').write_text(json.dumps([best['design']],indent=2))
PY
python evaluate.py "$run/config.yaml" "$prior/checks/28600/model.pth" trained_best.json trained_heldout.json --seed 447910 --trials 100 --trace
