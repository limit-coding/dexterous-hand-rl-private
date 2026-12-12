#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/friction31_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PYTHONPATH"
python friction31_src/hand_probe.py
