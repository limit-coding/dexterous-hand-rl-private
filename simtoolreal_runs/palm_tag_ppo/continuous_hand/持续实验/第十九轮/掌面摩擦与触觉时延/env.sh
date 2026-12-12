source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export PYTHONPATH="$PWD/surface19_src:$PWD/spawn18_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
