#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/palmoff29_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PYTHONPATH"
python palmcheck30_src/probe.py
