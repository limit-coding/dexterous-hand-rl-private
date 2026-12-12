#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
cd "$(dirname "$0")"
p=/tmp/lc_gmh15/artifacts/3090/spinX
until [ -s search_result.json ] && [ -s cycles_result.json ]; do sleep 20; done
python select.py
python evaluate.py "$p"/runs/00*/config.yaml "$p"/review_20261119_first/model.pth shortlist.json shortlist_results.json --seed 320711 --trials 100
python - <<'PY'
import json
from pathlib import Path
rows=json.loads(Path('shortlist_results.json').read_text())['rows']
best=max(rows,key=lambda r:(r['passed'],-r['drops'],r['median_min_2s_deg']))
Path('validation_design.json').write_text(json.dumps([best['design']]))
PY
python evaluate.py "$p"/runs/00*/config.yaml "$p"/review_20261119_first/model.pth validation_design.json heldout.json --seed 840967 --trials 100 --trace
