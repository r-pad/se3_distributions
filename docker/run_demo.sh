#!/usr/bin/env bash
# Usage: DATA=<folder filled by fetch_data.py> bash docker/run_demo.sh
# Needs an NVIDIA GPU. A stopped run continues where it was; delete <folder>/out to start again.
set -euo pipefail
DATA=$(realpath "${DATA:?set DATA to the folder filled by docker/fetch_data.py}")
IMAGE=${IMAGE:-se3-distributions:demo}
RUN=(docker run --rm --init --network none --cpus="${CPUS:-2}" --memory=24g --shm-size=1g
     -e OMP_NUM_THREADS="${CPUS:-2}" --name "${NAME:-se3-distributions-demo}" --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DATA:/data")
CPU_ONLY=(-e NVIDIA_VISIBLE_DEVICES=void)

"${RUN[@]}" "${CPU_ONLY[@]}" "$IMAGE" python /demo/prepare.py /data/raw /data/bop /data/results_PoseCNN_RSS2018 /data/ycb
"${RUN[@]}" --gpus all "$IMAGE" python /demo/evaluate.py features
"${RUN[@]}" "${CPU_ONLY[@]}" "$IMAGE" python /demo/evaluate.py pose_check
"${RUN[@]}" --gpus all "$IMAGE" python /demo/evaluate.py likelihood
"${RUN[@]}" "${CPU_ONLY[@]}" "$IMAGE" python /demo/evaluate.py report
