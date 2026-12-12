#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python scripts/run_calibration_web.py --open
