#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
cd "$(dirname "$0")"
p=/tmp/lc_gmh15/artifacts/3090/spinX
until test -s refine_result.json; do sleep 20; done
python - <<'PY'
from pathlib import Path
import json
rows=json.loads(Path('refine_result.json').read_text())['rows']
rows=sorted(rows,key=lambda r:(r['passed'],-r['drops'],r['window_ok']+r['tail_ok'],r['median_min_2s_deg']),reverse=True)
Path('refined_shortlist.json').write_text(json.dumps([r['design'] for r in rows[:6]]))
PY
python evaluate.py "$p"/runs/00*/config.yaml "$p"/review_20261119_first/model.pth refined_shortlist.json refined_scores.json --seed 981652 --trials 100
python - <<'PY'
from pathlib import Path
import json
rows=json.loads(Path('refined_scores.json').read_text())['rows']
best=max(rows,key=lambda r:(r['passed'],-r['drops'],r['median_min_2s_deg']))
Path('refined_best.json').write_text(json.dumps([best['design']],indent=2))
PY
python evaluate.py "$p"/runs/00*/config.yaml "$p"/review_20261119_first/model.pth refined_best.json refined_heldout.json --seed 691574 --trials 100 --trace
